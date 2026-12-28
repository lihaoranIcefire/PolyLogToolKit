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