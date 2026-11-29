"""csel_tuner: measure a cluster's collective algorithms and tune MPICH's
collective selection (see docs/design.md).

    campaign     one collmodel invocation: its units, one server per launch kind
    run_unit     one unit's run: journal, transport, strategy (create, extend, growth)
    variant      one collective under one variant: frame, jobs, runs, its algorithm models
    algo_model   one algorithm's model in its variant: data and fit (algo_model, algo_param_model)
    coll_algo    an algorithm's identity (entry, theta, inner), the catalog
    algo_params  param maps and their rules (param_<rule>)
    model_file   the model file (collmodel/7, collparam/1): load, save, append

    single       builder v1: model of one algorithm, T(N, ppn, m)
    multi        builder v2: all algorithms, sampled for selection
    tree         builder v3: regret decision tree -> MPICH selection JSON
    server       driver for the benchmark server (server/mpisrv)
    kinds, restrict, stages, growth, layouts, interp: conditions, restriction sets, stages of
                 compositional algorithms, growth classes, layouts and sizes, interpolation
"""
