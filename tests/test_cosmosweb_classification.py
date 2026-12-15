from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/steps'))
def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / 'scripts/steps' / (stem + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[stem] = module
    spec.loader.exec_module(module)
    return module

import pandas as pd
m=load('step_033_cosmosweb_download')
def test_qso_branch_not_interpreted_as_galaxy_properties():
    df=pd.DataFrame({'type':[0,2,1,np.nan], 'zfinal':[9,10,9,10], 'mass_med':[8,9,8,10]})
    selected=m.select_galaxies(df)
    assert selected.index.tolist()==[0]
    assert selected.source_type.eq(0).all()
    assert len(df)==4
    with pytest.raises(ValueError):m.select_galaxies(df.drop(columns='type'))
