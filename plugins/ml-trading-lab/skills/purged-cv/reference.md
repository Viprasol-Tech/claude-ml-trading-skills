# Sources (checked November 2026)

- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. Table of contents: https://media.wiley.com/product_data/excerpt/89/11194820/1119482089-118.pdf
  - ch. 7 Cross-Validation in Finance: 7.3 why k-fold fails, 7.4 purged k-fold (7.4.1 purging, 7.4.2 embargo), 7.5 bugs in scikit-learn CV
  - ch. 9 hyper-parameter tuning with CV; ch. 12 walk-forward and combinatorial purged CV (12.2, 12.4)
- scikit-learn TimeSeriesSplit (`gap`, `test_size` added in 0.24): https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- scikit-learn cross-validation guide (KFold assumes i.i.d.; shuffling time series inflates scores): https://scikit-learn.org/stable/modules/cross_validation.html
- CalibratedClassifierCV and FrozenEstimator: https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html
- purgedcv: https://pypi.org/project/purgedcv/
- skfolio CombinatorialPurgedCV: https://skfolio.org/generated/skfolio.model_selection.CombinatorialPurgedCV.html
- mlfinlab licence (all rights reserved): https://github.com/hudson-and-thames/mlfinlab
