# Nextora migration and compatibility

**Nextora** is the public identity for the independent Rust inference runtime.
The primary executable is `nextora`; its Rust library package is `nextora-engine`.
The auxiliary `nextora-cli` forwards to the same runtime. No alternative
provider runtime or additional inference route is installed.

## Install from source

```sh
git clone https://github.com/jamesoneill/nextora.git
cd nextora
cargo build --release --locked -p nextora-engine
./target/release/nextora doctor
```

## Update an existing clone

GitHub redirects the previous repository URL to `jamesoneill/nextora`.
To use the new address directly, run these commands in your checkout.

```sh
git remote set-url origin https://github.com/jamesoneill/nextora.git
git remote -v
```

For SSH, use `git@github.com:jamesoneill/nextora.git` in the first command.
Check that both fetch and push point to the new repository. If you set a
separate push URL, update it with `git remote set-url --push origin <url>`.

## Runtime compatibility

Existing settings profiles, model files and GGUF shard names are not
renamed automatically. The HTTP interface and native port 9070 are unchanged.
The native runtime no longer provides the retired provider/downloader interface
or the port 8080 service. Consult [current capabilities](NATIVE-ENGINE.md)
and [validation evidence](../VALIDATION.md) before migrating clients.

Historical release records and third-party attribution remain intact for
traceability. A name change does not certify universal GPU compatibility or
model quality.
