# acados、HPIPM 和 BLASFEO

本包的 `third_party/acados/` 提供实验所用默认 HPIPM 后端的 C/C++ 和汇编源码、C 接口、Python 建模接口、求解器生成模板及构建脚本。`interfaces/acados_c/` 是 acados 的 C 接口，`acados/ocp_nlp/` 是 SQP 实现，`external/hpipm/` 和 `external/blasfeo/` 分别对应内点 QP 和线性代数后端。论文代码的调用层从 `experiments/fixed_nmpc/backend.py` 开始。原实验固定版本如下。

| 上游 | commit | 包内许可证 |
|---|---|---|
| [acados v0.6.0](https://github.com/acados/acados/tree/503364817c872d474ab5bed219c26760ac267769) | `503364817c872d474ab5bed219c26760ac267769` | `acados/LICENSE` |
| [HPIPM](https://github.com/giaf/hpipm/tree/e3a56c1caddd7f12d125d84f337b9a9e5c186271) | `e3a56c1caddd7f12d125d84f337b9a9e5c186271` | `acados/external/hpipm/LICENSE.txt` |
| [BLASFEO](https://github.com/giaf/blasfeo/tree/d6251233923c9b475fe894fb729fb63ab693e301) | `d6251233923c9b475fe894fb729fb63ab693e301` | `acados/external/blasfeo/LICENSE.txt` |

这三个源码树由 Git 提交对象导出。可选 QP 后端、上游文档和示例集另可按上述 commit 获取。随包保留了一个调用三库的原生 QP 例程。Python 生成完整 OCP solver 时还需要 CasADi 3.7.2、模板渲染器 `t_renderer` 0.2.1 与相应运行依赖。按项目固定配置部署可运行 `python -m experiments.fixed_nmpc.bootstrap --root /absolute/path/to/env --jobs 4`；这个原始入口会下载固定依赖版本。板载回放另有登记的 Python 环境与模式要求，见 `experiments/onboard_hover_replay/PROTOCOL.md`。

## 仅使用包内源码构建并检查原生库

在源码包根目录运行。这里的 `GENERIC` 便于笔记本验证；板上延迟实验应使用其登记的架构及运行环境。临时副本可承接上游 CMake 生成的头文件。

```sh
workdir=$(mktemp -d)
cp -R third_party/acados "$workdir/src"
cmake -S "$workdir/src" -B "$workdir/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$workdir/install" \
  -DBUILD_SHARED_LIBS=ON -DACADOS_WITH_OPENMP=OFF \
  -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC -DBLASFEO_EXAMPLES=OFF
cmake --build "$workdir/build" --parallel 4
cmake --install "$workdir/build"
inc="$workdir/install/include"
lib="$workdir/install/lib"
cc "$workdir/src/examples/c/dense_qp.c" -I"$inc" -I"$inc/blasfeo/include" \
  -I"$inc/hpipm/include" -L"$lib" -Wl,-rpath,"$lib" \
  -lacados -lhpipm -lblasfeo -lm -o "$workdir/qp_smoke"
"$workdir/qp_smoke"
```

打包核验在 Apple Silicon 上完成，CMake 3.31.10，三库构建和安装通过。上游 QP 例程经 acados 调用 HPIPM/BLASFEO，返回 `STATUS: 0`，四个残差无穷范数的最大值为 `5.53e-11`。这是本机构建验证，板载复测应使用登记入口。
