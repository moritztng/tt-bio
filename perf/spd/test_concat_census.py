from concat_census import pairs, signature


def _calls(*specs):
    return {signature(shapes, dim): 1 for shapes, dim in specs}


def test_the_measured_pair_is_a_different_dim_group():
    # [N,U] x3 at dim=1 is lifted to [1,1,N,U] at dim 3; [1,1,N,U] x3 at dim=1 stays at dim 1.
    dd, ro = pairs(_calls(([(4096, 64)] * 3, 1), ([(1, 1, 4096, 64)] * 3, 1)))
    assert len(dd) == 1 and dd[0]["dims"] == {"1": [4], "3": [2]} and ro == []


def test_rank_alone_is_reported_apart():
    dd, ro = pairs(_calls(([(4096, 64)] * 3, -1), ([(1, 1, 4096, 64)] * 3, 3), ([(1, 4096, 64)] * 3, 2)))
    assert dd == [] and ro[0]["dims"] == {"3": [2, 3, 4]}


def test_different_parts_never_pair():
    dd, ro = pairs(_calls(([(1, 1, 4096, 64)] * 3, 1), ([(1, 1, 4096, 64)] * 2, 3), ([(1, 1, 4096, 32)] * 3, 3)))
    assert dd == [] and ro == []
