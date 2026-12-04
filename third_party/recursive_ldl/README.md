# Offline Recursive-LDL source

`osqp-source.tar.gz` contains the full tracked source tree from [laperss/osqp-recursive-ldl](https://github.com/laperss/osqp-recursive-ldl) at `5b2f9bc612be2f923bdd34f32a002d0586820fbd`. `qdldl-source.tar.gz` contains its [QDLDL submodule](https://github.com/oxfordcontrol/qdldl) at `7d16b70a10a152682204d745d814b6eb63dc5cd2`. The archives retain the original copyright, licenses, sources and documentation. Copies of both Apache 2.0 licenses and the bundled AMD license are alongside them.

The `.commit` files contain the original commit records. `prepare.sh` reconstitutes the two shallow checkouts locally and checks the full tracked tree and original Git commit IDs. A C/C++ compiler, Git and tar are required. From the package root, run

```sh
sh third_party/recursive_ldl/prepare.sh
python -m experiments.persson_ldl.native.build
```

The first command requires an unused `build/persson_ldl/osqp` directory. The second applies the project's pinned compatibility patch in the build directory and compiles its native bridge for the current host. To use an alternate checkout, pass its path to `prepare.sh`, then use `python -m experiments.persson_ldl.native.build --source PATH`.
