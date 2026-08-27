# CIFAR-10 Data Reacquisition

The 170,498,071-byte `cifar-10-python.tar.gz` file and the 186,214,114-byte
extracted `cifar-10-batches-py/` directory are not retained in the Syncthing
tree. The archive's recorded SHA-256 is
`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.

Reacquire the publisher archive from
https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz. On 2026-08-09, a
one-byte range request returned HTTP 206 with `application/x-gzip`. Verify the
SHA-256 before reuse and keep the downloaded raw archive device-local.
