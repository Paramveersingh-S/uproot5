# BSD 3-Clause License; see https://github.com/scikit-hep/uproot5/blob/main/LICENSE

import numpy as np
import pytest
import skhep_testdata

import uproot

pytest.importorskip("awkward")
pytest.importorskip("formulate")

def test_rntuple_expressions():
    filename = skhep_testdata.data_path("test_int_float_rntuple_v1-0-0-0.root")
    with uproot.open(filename) as f:
        rntuple = f["ntuple"]
        
        # Original array
        arrays = rntuple.arrays()
        assert "one_integers" in arrays.fields
        assert "two_floats" in arrays.fields
        
        # Test basic expression
        res = rntuple.arrays(["one_integers * 2"])
        assert "one_integers * 2" in res.fields
        assert np.all(res["one_integers * 2"] == arrays["one_integers"] * 2)
        
        # Test math function
        res = rntuple.arrays(["sqrt(two_floats)"])
        assert np.allclose(res["sqrt(two_floats)"], np.sqrt(arrays["two_floats"]))
        
        # Test cut
        res = rntuple.arrays(cut="one_integers > 1000") # using an actual possible value, or just a known cut
        assert len(res) == np.sum(arrays["one_integers"] > 1000)
        
        # Test aliases
        res = rntuple.arrays(["my_alias + 1"], aliases={"my_alias": "one_integers * 3"})
        assert "my_alias + 1" in res.fields
        assert np.all(res["my_alias + 1"] == arrays["one_integers"] * 3 + 1)
