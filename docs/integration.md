# Integrating Easy Mlearning into your software

Five supported ways to use the library, from tightest to loosest coupling:

| Route | Use it when | Entry point |
|---|---|---|
| [C++ library](#1-c-applications) | you are writing a C++ application | `#include <eml/eml.hpp>`, link `eml::eml` |
| [Deployment artifact](#2-shipping-a-trained-model) | training and serving happen in different processes | `SavedModel` (`eml/deploy/model_file.hpp`) |
| [HTTP service](#3-web-services) | a website, app backend or microservice needs predictions | `eml_example_http_inference_server` |
| [C API / FFI](#4-other-languages-c-api) | your stack is Python, Go, Rust, Node, Java, ... | `libeml_c` + `include/eml/c_api.h` |
| [CLI](#5-cli-scripts-and-batch-jobs) | scripts, cron jobs, batch pipelines, no code needed | `eml` binary |

## 1. C++ applications

Build and install once:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix /usr/local     # or any prefix
```

Then any CMake project can consume it:

```cmake
find_package(eml CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE eml::eml)
```

```cpp
#include <eml/eml.hpp>

int main() {
  eml::Dataset data = eml::load_dataset("customers.csv", "churn");
  eml::RandomForestClassifier forest;
  forest.set_param("n_estimators", 200);
  forest.fit(data.X, data.y_class);
  auto risk = forest.predict(data.X);
  return 0;
}
```

Alternatives without installing: `add_subdirectory(easy-mlearning)` or
`FetchContent` (both create the same `eml::eml` target). Ask CMake for the
installed package with `-DCMAKE_PREFIX_PATH=/your/prefix`.

The `libeml_c` shared library and the `eml` CLI are installed next to the
static library (`bin/` and `lib/`).

## 2. Shipping a trained model

Train anywhere, ship one `.eml` file, load it at runtime:

```cpp
#include <eml/deploy/model_file.hpp>

const eml::SavedModel model = eml::SavedModel::load("fraud.eml");
const eml::DataFrame rows = eml::read_csv("transactions.csv");
const eml::Labels predictions = model.predict_labels(rows);   // classes
const eml::Mat probabilities = model.predict_proba(rows);      // if supported
```

`SavedModel` also stores the column encoding learned during training, so the
serving code never has to remember how categorical features were one-hot
encoded. The same file is what `eml predict` / `eml eval` / `eml inspect`
consume, and what the Python binding saves.

## 3. Web services

### Ready-made inference server

`examples/http_inference_server.cpp` is a dependency-free HTTP/1.1 server
(POSIX sockets) that wraps a `SavedModel`:

```bash
# train something first
eml train --data iris.csv --target species --model random_forest_classifier --output iris.eml

# serve it
./build/eml_example_http_inference_server --model iris.eml --port 8000
```

```bash
curl localhost:8000/health
# {"status": "ok", "model": "random_forest_classifier"}

curl -X POST --data-binary @iris.csv localhost:8000/predict
# {"predictions": ["setosa", ...], "probabilities": [[1, 0, 0], ...]}
```

The request body is CSV with a header (the target column is ignored), so any
language that can POST text can use it. Requests are handled sequentially;
spawn a `std::thread` per connection if you need concurrency (`SavedModel`
prediction is const and thread safe).

### Python web apps

The bindings work in FastAPI/Flask/Django:

```python
from fastapi import FastAPI
import eml, numpy as np

app = FastAPI()
model = eml.Model.load("iris.eml")

@app.post("/predict")
def predict(rows: list[list[float]]):
    X = np.array(rows, dtype=np.float64)
    return {"predictions": model.predict(X).tolist(),
            "probabilities": model.predict_proba(X).tolist()}
```

### Wiring into an existing service

- **Microservice**: deploy the HTTP server above (or your own thin handler)
  and call it over HTTP from the website backend.
- **Embedded**: link `eml::eml` or `libeml_c` directly into your service - no
  separate process, sub-millisecond inference.
- **Batch**: train nightly with the CLI, publish a new `.eml` file, hot-reload
  the server.

## 4. Other languages (C API)

`libeml_c.so` exposes a plain C ABI (see `include/eml/c_api.h`): model handles,
fit/predict/proba on row-major `double` buffers, save/load, and runtime queries
(`eml_backend_name`, `eml_num_threads`, ...). Errors set a thread-local message
readable with `eml_last_error()`.

**Python** (official, `python/eml`):

```python
import eml
model = eml.Model("random_forest_classifier", n_estimators=100)
model.fit(X, y)              # numpy arrays
model.save("model.eml")
```

**Go** (cgo sketch):

```go
/*
#cgo LDFLAGS: -L${SRCDIR}/lib -lem_c
#include "eml/c_api.h"
*/
import "C"

model := C.eml_model_create(C.CString("ridge"))
C.eml_model_fit(model, (*C.double)(unsafe.Pointer(&X[0])), C.int64_t(n), C.int64_t(p),
                (*C.double)(unsafe.Pointer(&y[0])))
```

**Rust** (bindgen over `c_api.h`, or a hand-written `extern "C"` block), **Node**
(`ffi-napi` / `koffi`), **Java** (JNI wrapper) and **C#**
(`DllImport("eml_c")`) follow the same pattern.

## 5. CLI scripts and batch jobs

The `eml` binary is a complete no-code interface:

```bash
eml train   --data data.csv --target price --model gradient_boosting_regressor --output price.eml
eml eval    --model price.eml --data new.csv
eml predict --model price.eml --data new.csv --output predictions.csv
eml gridsearch --data data.csv --target price --model ridge --grid "alpha=0.1,1,10"
```

Use it from shell scripts, cron, Airflow steps, GitHub Actions, or a Makefile.
`train` prints a profile (fit time, latency, model size, peak RSS, complexity)
so jobs can log their cost.

## 6. Docker

A multi-stage `Dockerfile` builds the CLI + inference runtime into a slim image:

```bash
docker build -t eml .
docker run --rm eml train --data /data/x.csv --target y --model ridge --output /data/m.eml
docker run --rm -v "$PWD:/data" eml predict --model /data/m.eml --data /data/x.csv
```

Docker is not required - the runtime only needs libgomp (OpenMP).

## 7. Edge and mobile

- Build with `-DEML_SINGLE_PRECISION=ON` for half the memory.
- Use `libeml_c` from Swift/Kotlin/ObjC via the platform FFI.
- Model files are compact (tree ensembles are typically ~2x smaller than the
  equivalent pickle); see the profiling output from `eml train`.
- CUDA/OpenCL backends can be compiled in for accelerator-equipped devices.

## Data interchange

Inputs come as CSV, TSV or Parquet (`eml::read_csv`, `eml::read_parquet`,
`eml::DataFrame`), or as dense `eml::Mat` buffers if you build them yourself.
Outputs: plain matrices/vectors, `DataFrame` (CSV), and `.eml` model files.

There is no JSON reader in the core library - convert JSON to CSV/table in your
service layer (as the HTTP example does: it accepts CSV).
