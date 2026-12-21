# Easy Mlearning examples

Runnable programs on synthetic and real data. The full walkthrough (datasets,
expected output, CLI equivalents) is in [../docs/examples.md](../docs/examples.md).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

./build/eml_example_real_iris        # iris classification
./build/eml_example_real_wine        # wine + pipeline + deployment
./build/eml_example_real_diabetes    # regression
./build/eml_example_real_cancer      # feature selection
./build/eml_example_blobs_forest     # random forest on synthetic data
./build/eml_example_tensor_xor       # autograd / neural network
./build/eml_example_http_inference_server --model iris.eml --port 8000   # serve a model
examples/real_data_cli.sh           # the CLI workflow on iris
```

The CSVs in [data/](data/) are classic public datasets exported by
`scripts/export_datasets.py`; see [data/README.md](data/README.md) for sources.
