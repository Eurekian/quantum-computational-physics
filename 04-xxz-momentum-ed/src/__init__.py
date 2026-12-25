r"""ED package: ED for the J1-J2 XXZ ring.

Modules (dependency order, see results/conventions):

    params -> basis -> hamiltonian -> symmetry -> solvers -> observables -> pipeline
                                    \-----------> checks ---> pipeline

Only ``pipeline`` has side effects (writes files); everything else is made of
pure functions / small dataclasses so it can be unit-tested in isolation.
"""
