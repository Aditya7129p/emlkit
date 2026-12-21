// Minimal HTTP inference server (POSIX sockets, no dependencies).
//
//   ./build/eml_example_http_inference_server --model iris.eml [--port 8000] [--host 0.0.0.0]
//
// Endpoints:
//   GET  /health   -> {"status":"ok","model":...}
//   POST /predict  -> body is CSV with a header row (same columns as training;
//                     the target column is ignored). Returns JSON with class
//                     names and probabilities for classifiers, values for
//                     regressors.
//
// Requests are served sequentially; wrap the handler in std::thread for
// concurrent serving (SavedModel prediction is const and thread safe).

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "eml/data/dataset.hpp"
#include "eml/deploy/model_file.hpp"

using namespace eml;

namespace {

std::string json_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c;
    }
  }
  return out;
}

std::string format_real(Real value) {
  std::ostringstream os;
  os.precision(6);
  os << value;
  return os.str();
}

std::string predict_json(const SavedModel& model, const std::string& csv_body) {
  std::istringstream stream(csv_body);
  const DataFrame table = read_csv(stream);
  std::ostringstream json;
  if (model.is_classifier()) {
    const Labels labels = model.predict_labels(table);
    Mat proba;
    try {
      proba = model.predict_proba(table);
    } catch (const std::exception&) {
    }
    const auto& classes = model.encoder().classes();
    json << "{\"predictions\": [";
    for (Size i = 0; i < labels.size(); ++i) {
      if (i) json << ", ";
      const int label = labels[i];
      const std::string name = label >= 0 && label < static_cast<int>(classes.size())
                                   ? classes[static_cast<Size>(label)]
                                   : std::to_string(label);
      json << "\"" << json_escape(name) << "\"";
    }
    json << "]";
    if (proba.rows() > 0) {
      json << ", \"probabilities\": [";
      for (Index i = 0; i < proba.rows(); ++i) {
        if (i) json << ", ";
        json << "[";
        for (Index c = 0; c < proba.cols(); ++c) {
          if (c) json << ", ";
          json << format_real(proba(i, c));
        }
        json << "]";
      }
      json << "]";
    }
    json << "}";
  } else if (model.is_regressor()) {
    const Vec values = model.predict_values(table);
    json << "{\"predictions\": [";
    for (Size i = 0; i < values.size(); ++i) {
      if (i) json << ", ";
      json << format_real(values[i]);
    }
    json << "]}";
  } else {
    throw ValueError("model is neither a classifier nor a regressor");
  }
  return json.str();
}

}  // namespace

#ifndef _WIN32

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

HttpRequest read_request(int client) {
  std::string buffer;
  char chunk[8192];
  Size header_end = std::string::npos;
  while ((header_end = buffer.find("\r\n\r\n")) == std::string::npos) {
    const ssize_t n = ::read(client, chunk, sizeof(chunk));
    if (n <= 0) throw Error("connection closed");
    buffer.append(chunk, static_cast<Size>(n));
    if (buffer.size() > (64u << 20)) throw Error("request too large");
  }
  HttpRequest request;
  std::istringstream head(buffer.substr(0, header_end));
  std::string line;
  std::getline(head, line);
  std::istringstream first(line);
  first >> request.method >> request.path;
  Size content_length = 0;
  while (std::getline(head, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = line.substr(0, colon);
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (key == "content-length") content_length = static_cast<Size>(std::stoul(line.substr(colon + 1)));
  }
  const Size body_start = header_end + 4;
  while (buffer.size() - body_start < content_length) {
    const ssize_t n = ::read(client, chunk, sizeof(chunk));
    if (n <= 0) break;
    buffer.append(chunk, static_cast<Size>(n));
  }
  request.body = buffer.substr(body_start, content_length);
  return request;
}

void send_response(int client, int status, const std::string& content_type,
                   const std::string& body) {
  const char* reason = status == 200 ? "OK" : status == 404 ? "Not Found" : "Bad Request";
  std::ostringstream response;
  response << "HTTP/1.1 " << status << " " << reason << "\r\n"
           << "Content-Type: " << content_type << "\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
  const std::string text = response.str();
  const ssize_t written = ::write(client, text.data(), text.size());
  (void)written;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string host = "0.0.0.0";
  int port = 8000;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (arg == "--host" && i + 1 < argc) host = argv[++i];
    else {
      std::cerr << "unknown argument: " << arg << "\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << "usage: " << argv[0] << " --model model.eml [--port 8000] [--host 0.0.0.0]\n";
    return 2;
  }

  try {
    const SavedModel model = SavedModel::load(model_path);

    const int server = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) throw Error("cannot create socket");
    int reuse = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1)
      throw ValueError("invalid host address '" + host + "'");
    if (::bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0)
      throw Error("cannot bind " + host + ":" + std::to_string(port));
    ::listen(server, 16);

    std::cout << "serving " << model.estimator().name() << " on http://" << host << ":" << port
              << "\n  GET  /health\n  POST /predict   (CSV body with header)\n";

    for (;;) {
      sockaddr_in client_address{};
      socklen_t client_len = sizeof(client_address);
      const int client = ::accept(server, reinterpret_cast<sockaddr*>(&client_address), &client_len);
      if (client < 0) continue;
      try {
        const HttpRequest request = read_request(client);
        if (request.method == "GET" && request.path == "/health") {
          send_response(client, 200, "application/json",
                        "{\"status\": \"ok\", \"model\": \"" + json_escape(model.estimator().name()) +
                            "\"}");
        } else if (request.method == "POST" && request.path == "/predict") {
          send_response(client, 200, "application/json", predict_json(model, request.body));
        } else {
          send_response(client, 404, "application/json", "{\"error\": \"not found\"}");
        }
      } catch (const std::exception& e) {
        send_response(client, 400, "application/json",
                      "{\"error\": \"" + json_escape(e.what()) + "\"}");
      }
      ::close(client);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}

#else

int main() {
  std::cerr << "the HTTP inference server example requires POSIX sockets\n";
  return 1;
}

#endif
