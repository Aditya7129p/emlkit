#include "eml/naive_bayes/naive_bayes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <sstream>

namespace eml {
namespace {

constexpr Real kLog2Pi = 1.8378770664093454836;  // log(2 * pi)

void check_xy(const Mat& X, const Labels& y, const char* who) {
  if (X.rows() != static_cast<Index>(y.size()))
    throw ShapeError(std::string(who) + ": X/y length mismatch");
  if (X.rows() == 0) throw ValueError(std::string(who) + ": empty training data");
  if (X.cols() == 0) throw ValueError(std::string(who) + ": no features");
}

void check_ready(const Mat& X, Index n_features, bool fitted, const char* who) {
  if (!fitted) throw NotFittedError(std::string(who) + ": not fitted");
  check_features(X, n_features, who);
}

/// Row-wise softmax of log scores (log-sum-exp), robust to -inf entries.
Mat softmax_rows(const Mat& log_scores) {
  Mat out(log_scores.rows(), log_scores.cols());
  for (Index i = 0; i < log_scores.rows(); ++i) {
    Real max_v = -std::numeric_limits<Real>::infinity();
    for (Index c = 0; c < log_scores.cols(); ++c) max_v = std::max(max_v, log_scores(i, c));
    if (!std::isfinite(max_v)) {
      const Real uniform = 1 / static_cast<Real>(std::max<Index>(1, log_scores.cols()));
      for (Index c = 0; c < log_scores.cols(); ++c) out(i, c) = uniform;
      continue;
    }
    Real denom = 0;
    for (Index c = 0; c < log_scores.cols(); ++c) {
      out(i, c) = std::exp(log_scores(i, c) - max_v);
      denom += out(i, c);
    }
    for (Index c = 0; c < log_scores.cols(); ++c) out(i, c) /= denom;
  }
  return out;
}

int argmax_row(const Mat& scores, Index i) {
  int best = 0;
  for (Index c = 1; c < scores.cols(); ++c)
    if (scores(i, c) > scores(i, best)) best = static_cast<int>(c);
  return best;
}

Labels argmax_labels(const Mat& scores, const std::vector<int>& classes) {
  Labels out(static_cast<Size>(scores.rows()));
  for (Index i = 0; i < scores.rows(); ++i)
    out[static_cast<Size>(i)] = classes[static_cast<Size>(argmax_row(scores, i))];
  return out;
}

void validate_class_prior(const Vec& prior, Size n_classes, const char* who) {
  if (prior.size() != n_classes)
    throw ValueError(std::string(who) + ": class_prior has " + std::to_string(prior.size()) +
                     " entries, expected " + std::to_string(n_classes));
  Real total = 0;
  for (Real v : prior) {
    if (v < 0) throw ValueError(std::string(who) + ": class_prior entries must be >= 0");
    total += v;
  }
  if (!(total > 0)) throw ValueError(std::string(who) + ": class_prior must have a positive sum");
}

Vec make_class_log_prior(const Vec& counts, bool fit_prior, bool has_prior, const Vec& prior,
                         const char* who) {
  const Size k = counts.size();
  Vec out(k);
  if (has_prior) {
    validate_class_prior(prior, k, who);
    Real total = 0;
    for (Real v : prior) total += v;
    for (Size c = 0; c < k; ++c) out[c] = std::log(prior[c] / total);
  } else if (fit_prior) {
    Real total = 0;
    for (Real v : counts) total += v;
    for (Size c = 0; c < k; ++c) out[c] = std::log(counts[c] / total);
  } else {
    const Real uniform = -std::log(static_cast<Real>(k));
    for (Size c = 0; c < k; ++c) out[c] = uniform;
  }
  return out;
}

Vec parse_prior(const std::string& text) {
  Vec out;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto not_space = [](char ch) { return !std::isspace(static_cast<unsigned char>(ch)); };
    item.erase(item.begin(), std::find_if(item.begin(), item.end(), not_space));
    item.erase(std::find_if(item.rbegin(), item.rend(), not_space).base(), item.end());
    if (item.empty()) continue;
    try {
      Size pos = 0;
      const double value = std::stod(item, &pos);
      if (pos != item.size()) throw std::invalid_argument("trailing characters");
      out.push_back(value);
    } catch (...) {
      throw ValueError("class_prior: invalid number '" + item + "'");
    }
  }
  return out;
}

std::string format_prior(const Vec& prior) {
  std::ostringstream os;
  for (Size i = 0; i < prior.size(); ++i) {
    if (i) os << ',';
    os << prior[i];
  }
  return os.str();
}

}  // namespace

// --- GaussianNB -------------------------------------------------------------

void GaussianNB::fit(const Mat& X, const Labels& y) {
  check_xy(X, y, "GaussianNB");
  if (var_smoothing_ < 0) throw ValueError("GaussianNB: var_smoothing must be >= 0");

  classes_ = unique_labels(y);
  if (classes_.empty()) throw ValueError("GaussianNB: no classes in y");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();

  theta_ = Mat(k, p, Real(0));
  var_ = Mat(k, p, Real(0));
  class_prior_.assign(static_cast<Size>(k), 0);
  std::vector<Index> counts(static_cast<Size>(k), 0);
  for (Index i = 0; i < n; ++i) counts[static_cast<Size>(encoded[static_cast<Size>(i)])] += 1;
  for (int c = 0; c < k; ++c)
    class_prior_[static_cast<Size>(c)] = static_cast<Real>(counts[static_cast<Size>(c)]) /
                                        static_cast<Real>(n);

  for (int c = 0; c < k; ++c) {
    for (Index j = 0; j < p; ++j) {
      Real sum = 0;
      Index m = 0;
      for (Index i = 0; i < n; ++i) {
        if (encoded[static_cast<Size>(i)] != c) continue;
        const Real v = X(i, j);
        if (is_nan(v)) continue;
        sum += v;
        ++m;
      }
      if (m == 0) continue;
      const Real mean = sum / static_cast<Real>(m);
      theta_(c, j) = mean;
      if (m > 1) {
        Real s2 = 0;
        for (Index i = 0; i < n; ++i) {
          if (encoded[static_cast<Size>(i)] != c) continue;
          const Real v = X(i, j);
          if (is_nan(v)) continue;
          const Real d = v - mean;
          s2 += d * d;
        }
        var_(c, j) = s2 / static_cast<Real>(m);
      }
    }
  }

  // Smoothing term: var_smoothing * largest per-feature variance (NaN aware).
  Real max_var = 0;
  for (Index j = 0; j < p; ++j) {
    Real sum = 0;
    Index m = 0;
    for (Index i = 0; i < n; ++i) {
      const Real v = X(i, j);
      if (is_nan(v)) continue;
      sum += v;
      ++m;
    }
    if (m == 0) continue;
    const Real mean = sum / static_cast<Real>(m);
    Real s2 = 0;
    for (Index i = 0; i < n; ++i) {
      const Real v = X(i, j);
      if (is_nan(v)) continue;
      const Real d = v - mean;
      s2 += d * d;
    }
    max_var = std::max(max_var, s2 / static_cast<Real>(m));
  }
  epsilon_ = var_smoothing_ * max_var;
  for (int c = 0; c < k; ++c)
    for (Index j = 0; j < p; ++j) var_(c, j) += epsilon_;

  fitted_ = true;
}

Mat GaussianNB::joint_log_likelihood(const Mat& X) const {
  const int k = static_cast<int>(classes_.size());
  Mat out(X.rows(), k);
  for (int c = 0; c < k; ++c) {
    const Real log_prior = std::log(std::max(class_prior_[static_cast<Size>(c)], Real(1e-300)));
    for (Index i = 0; i < X.rows(); ++i) {
      Real ll = log_prior;
      bool possible = true;
      for (Index j = 0; j < X.cols(); ++j) {
        const Real x = X(i, j);
        if (is_nan(x)) continue;
        const Real v = var_(c, j);
        const Real diff = x - theta_(c, j);
        if (v > 0) {
          ll += -0.5 * (kLog2Pi + std::log(v) + diff * diff / v);
        } else if (diff != 0) {
          possible = false;
          break;
        }
      }
      out(i, c) = possible ? ll : -std::numeric_limits<Real>::infinity();
    }
  }
  return out;
}

Labels GaussianNB::predict(const Mat& X) const {
  check_ready(X, theta_.cols(), fitted_, "GaussianNB");
  return argmax_labels(joint_log_likelihood(X), classes_);
}

Mat GaussianNB::predict_proba(const Mat& X) const {
  check_ready(X, theta_.cols(), fitted_, "GaussianNB");
  return softmax_rows(joint_log_likelihood(X));
}

ParamMap GaussianNB::get_params() const {
  ParamMap p;
  p.set("var_smoothing", var_smoothing_);
  return p;
}

void GaussianNB::set_param(const std::string& key, const ParamValue& value) {
  if (key == "var_smoothing") var_smoothing_ = as_real(value);
  else throw ValueError("gaussian_nb: unknown parameter '" + key + "'");
}

void GaussianNB::save(BinaryWriter& w) const {
  write_all(w, var_smoothing_, theta_, var_, class_prior_, classes_, epsilon_, fitted_);
}

void GaussianNB::load(BinaryReader& r) {
  read_all(r, var_smoothing_, theta_, var_, class_prior_, classes_, epsilon_, fitted_);
}

// --- MultinomialNB ----------------------------------------------------------

void MultinomialNB::fit(const Mat& X, const Labels& y) {
  check_xy(X, y, "MultinomialNB");
  if (alpha_ < 0) throw ValueError("MultinomialNB: alpha must be >= 0");
  for (Index i = 0; i < X.rows(); ++i)
    for (Index j = 0; j < X.cols(); ++j)
      if (X(i, j) < 0)
        throw ValueError("MultinomialNB: negative feature values are not allowed");

  classes_ = unique_labels(y);
  if (classes_.empty()) throw ValueError("MultinomialNB: no classes in y");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();

  class_count_.assign(static_cast<Size>(k), 0);
  feature_count_ = Mat(k, p, Real(0));
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    class_count_[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j) feature_count_(c, j) += X(i, j);
  }

  class_log_prior_ = make_class_log_prior(class_count_, fit_prior_, has_class_prior_, class_prior_,
                                          "MultinomialNB");

  feature_log_prob_ = Mat(k, p, Real(0));
  for (int c = 0; c < k; ++c) {
    Real total = 0;
    for (Index j = 0; j < p; ++j) total += feature_count_(c, j);
    const Real denom = total + alpha_ * static_cast<Real>(p);
    for (Index j = 0; j < p; ++j) {
      const Real num = feature_count_(c, j) + alpha_;
      feature_log_prob_(c, j) =
          (num > 0 && denom > 0) ? std::log(num / denom) : -std::numeric_limits<Real>::infinity();
    }
  }
  fitted_ = true;
}

Mat MultinomialNB::joint_log_likelihood(const Mat& X) const {
  const int k = static_cast<int>(classes_.size());
  Mat out(X.rows(), k);
  for (Index i = 0; i < X.rows(); ++i) {
    for (int c = 0; c < k; ++c) {
      Real v = class_log_prior_[static_cast<Size>(c)];
      for (Index j = 0; j < X.cols(); ++j) {
        const Real x = X(i, j);
        if (x == 0) continue;  // avoids 0 * -inf for zero counts with alpha = 0
        v += x * feature_log_prob_(c, j);
      }
      out(i, c) = v;
    }
  }
  return out;
}

Labels MultinomialNB::predict(const Mat& X) const {
  check_ready(X, feature_log_prob_.cols(), fitted_, "MultinomialNB");
  return argmax_labels(joint_log_likelihood(X), classes_);
}

Mat MultinomialNB::predict_proba(const Mat& X) const {
  check_ready(X, feature_log_prob_.cols(), fitted_, "MultinomialNB");
  return softmax_rows(joint_log_likelihood(X));
}

ParamMap MultinomialNB::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("fit_prior", fit_prior_);
  if (has_class_prior_) p.set("class_prior", format_prior(class_prior_));
  return p;
}

void MultinomialNB::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") {
    alpha_ = as_real(value);
  } else if (key == "fit_prior") {
    fit_prior_ = as_bool(value);
  } else if (key == "class_prior") {
    if (std::holds_alternative<std::monostate>(value)) {
      set_class_prior({});
    } else if (const auto* text = std::get_if<std::string>(&value)) {
      set_class_prior(parse_prior(*text));
    } else {
      throw ValueError("multinomial_nb: class_prior must be a comma separated string");
    }
  } else {
    throw ValueError("multinomial_nb: unknown parameter '" + key + "'");
  }
}

void MultinomialNB::save(BinaryWriter& w) const {
  write_all(w, alpha_, fit_prior_, has_class_prior_, class_prior_, feature_log_prob_,
            class_log_prior_, feature_count_, class_count_, classes_, fitted_);
}

void MultinomialNB::load(BinaryReader& r) {
  read_all(r, alpha_, fit_prior_, has_class_prior_, class_prior_, feature_log_prob_,
           class_log_prior_, feature_count_, class_count_, classes_, fitted_);
}

// --- BernoulliNB ------------------------------------------------------------

void BernoulliNB::fit(const Mat& X, const Labels& y) {
  check_xy(X, y, "BernoulliNB");
  if (alpha_ < 0) throw ValueError("BernoulliNB: alpha must be >= 0");

  classes_ = unique_labels(y);
  if (classes_.empty()) throw ValueError("BernoulliNB: no classes in y");
  const Labels encoded = encode_labels(y, classes_);
  const int k = static_cast<int>(classes_.size());
  const Index n = X.rows();
  const Index p = X.cols();

  class_count_.assign(static_cast<Size>(k), 0);
  feature_count_ = Mat(k, p, Real(0));
  for (Index i = 0; i < n; ++i) {
    const int c = encoded[static_cast<Size>(i)];
    class_count_[static_cast<Size>(c)] += 1;
    for (Index j = 0; j < p; ++j)
      if (X(i, j) > binarize_) feature_count_(c, j) += 1;
  }

  class_log_prior_ = make_class_log_prior(class_count_, fit_prior_, false, {}, "BernoulliNB");

  feature_log_prob_ = Mat(k, p, Real(0));
  feature_log_neg_prob_ = Mat(k, p, Real(0));
  for (int c = 0; c < k; ++c) {
    const Real denom = class_count_[static_cast<Size>(c)] + 2 * alpha_;
    for (Index j = 0; j < p; ++j) {
      const Real num = feature_count_(c, j) + alpha_;
      const Real prob = denom > 0 ? num / denom : 0.5;
      feature_log_prob_(c, j) =
          prob > 0 ? std::log(prob) : -std::numeric_limits<Real>::infinity();
      feature_log_neg_prob_(c, j) =
          prob < 1 ? std::log1p(-prob) : -std::numeric_limits<Real>::infinity();
    }
  }
  fitted_ = true;
}

Mat BernoulliNB::joint_log_likelihood(const Mat& X) const {
  const int k = static_cast<int>(classes_.size());
  Mat out(X.rows(), k);
  for (Index i = 0; i < X.rows(); ++i) {
    for (int c = 0; c < k; ++c) {
      Real v = class_log_prior_[static_cast<Size>(c)];
      for (Index j = 0; j < X.cols(); ++j) {
        v += X(i, j) > binarize_ ? feature_log_prob_(c, j) : feature_log_neg_prob_(c, j);
      }
      out(i, c) = v;
    }
  }
  return out;
}

Labels BernoulliNB::predict(const Mat& X) const {
  check_ready(X, feature_log_prob_.cols(), fitted_, "BernoulliNB");
  return argmax_labels(joint_log_likelihood(X), classes_);
}

Mat BernoulliNB::predict_proba(const Mat& X) const {
  check_ready(X, feature_log_prob_.cols(), fitted_, "BernoulliNB");
  return softmax_rows(joint_log_likelihood(X));
}

ParamMap BernoulliNB::get_params() const {
  ParamMap p;
  p.set("alpha", alpha_);
  p.set("binarize", binarize_);
  p.set("fit_prior", fit_prior_);
  return p;
}

void BernoulliNB::set_param(const std::string& key, const ParamValue& value) {
  if (key == "alpha") alpha_ = as_real(value);
  else if (key == "binarize") binarize_ = as_real(value);
  else if (key == "fit_prior") fit_prior_ = as_bool(value);
  else throw ValueError("bernoulli_nb: unknown parameter '" + key + "'");
}

void BernoulliNB::save(BinaryWriter& w) const {
  write_all(w, alpha_, binarize_, fit_prior_, feature_log_prob_, feature_log_neg_prob_,
            feature_count_, class_count_, class_log_prior_, classes_, fitted_);
}

void BernoulliNB::load(BinaryReader& r) {
  read_all(r, alpha_, binarize_, fit_prior_, feature_log_prob_, feature_log_neg_prob_,
           feature_count_, class_count_, class_log_prior_, classes_, fitted_);
}

}  // namespace eml
