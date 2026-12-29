# PolyLogToolkit

Formalizing ideas about multiple polylogarithms and its potential on creating an integral motivic cohomology theory, developed by *Christian Zickert*, *Dani Kaufman*, *Zachary Greenberg* and *Haoran Li* around 2021-2024. For a reference, please see

1. [The Lie coalgebra of multiple polylogarithms](https://arxiv.org/abs/2203.11588)
2. [Hopf algebras of multiple polylogarithms, and holomorphic 1-forms](https://arxiv.org/abs/2211.08337)
3. [Hopf Algebra of Multiple Polylogarithms and Associated Mixed Hodge Structures](https://lihaoranicefire.github.io/math/papers/HopfAlgebraOfMultiplePolylogarithmsAndAssociatedMixedHodgeStructures.pdf)

## Implementation

### Mathematica
**PolyLogToolkit.wl** is a mathematica script implemented to support symbolic computations of multiple polylogarithms. For more details, please read `doc/wlscript_doc.md`


### Julia
**PolyLogToolkit.jl** is a Julia script implemented to support symbolic computations of multiple polylogarithms. For more details, please go through `PolyLogToolKit.ipynb`

The executable Julia cells from the notebook are also available as `src/PolyLogToolKitNotebook.jl`. After installing its Julia dependencies (listed at the top of the file), run it from the repository root with `julia src/PolyLogToolKitNotebook.jl`, or load it in a Julia Jupyter notebook with `include(joinpath(pwd(), "src", "PolyLogToolKitNotebook.jl"))`. The Colab-only Julia installer cell and Markdown cells are not part of this script.

### Julia tests

Run the lightweight unit tests from the repository root with:

```sh
julia test/basicTest.jl
```

The tests load `src/PolyLogToolKit.jl` directly and cover helper functions, symbol construction, the base case of `Phi`, the notebook's fundamental-column, complementary-entry, monodromy, inversion, variation-matrix, and weight-six `Phi` examples. This includes a full small variation matrix and selected exact entries from the larger examples. The notebook runner remains a demo script; its display output and memory-size diagnostics are not run as part of the unit tests.
