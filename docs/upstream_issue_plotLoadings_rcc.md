# `plotLoadings()` fails for `rcc` because `selectVar.rcc` is not registered

## Summary

In mixOmics 6.39.0, `selectVar()` has no `rcc` method even though
`plotLoadings.rcc` (through the shared PLS implementation) calls
`selectVar(object, ...)`. As a result, `plotLoadings(fit)` fails for an `rcc`
fit with:

```text
no applicable method for 'selectVar' applied to an object of class "rcc"
```

## Environment

- R 4.6.1
- mixOmics 6.39.0
- mixOmics commit `b46a71a431d95435da6578ea4652b5e7dec69132`
- Data: `linnerud` from mixOmics

## Reproducer

```r
suppressPackageStartupMessages(library(mixOmics))
data(linnerud)

X <- as.matrix(linnerud$exercise)
Y <- as.matrix(linnerud$physiological)
fit <- rcc(X, Y, ncomp = 3, lambda1 = 0.1, lambda2 = 0.1)

pdf(NULL)
plotLoadings(fit, comp = 1, block = "X")
dev.off()
```

## Expected behavior

`plotLoadings()` returns the contribution data for the selected block, as it
does for PLS fits.

## Actual behavior

`plotLoadings()` dispatches to the shared PLS loading plot, which calls
`selectVar()`. `selectVar` has no `rcc` method, so the call errors before
plotting.

## Workaround

The PLS implementation applies unchanged to the `loadings` and `names`
components of an `rcc` object. Registering it explicitly makes both
`selectVar()` and `plotLoadings()` work:

```r
selectVar.rcc <- mixOmics:::selectVar.mixo_pls
selected <- selectVar(fit, comp = 1)
plotLoadings(fit, comp = 1, block = "X")
```

For `linnerud`, component 1, this returns:

```text
X: Chins -0.06515786, Situps -0.01689736, Jumps 0.01387439
Y: Waist  0.479087839, Weight -0.029501576, Pulse -0.008602788
```

`selectVar()` preserves the variable names. In mixOmics 6.39.0 the
`plotLoadings()` return value keeps the same order and values but its
`importance` data frame uses positional row names (`1`, `2`, `3`).

## Suggested upstream fix

Add a `selectVar.rcc` method that delegates to `selectVar.mixo_pls`, or point
`selectVar` at the existing PLS method for `rcc` objects. The Python port
implements the underlying `get.name.and.value` ordering directly and validates
`block` against `X`/`Y`; the oracle test registers the R method above to verify
name order and values against live R.
