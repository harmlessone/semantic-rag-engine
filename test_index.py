import pytest
from index import Index

def test_persistence(tmp_path):
    path=tmp_path/"index.db"
    store=Index(path,"test")
    store.replace([{"source":"a","text":"a"},{"source":"b","text":"b"}],[[1,0],[0,1]])
    assert Index(path,"test").search([0,2],1)[0]["source"]=="b"
    with pytest.raises(ValueError):
        Index(path,"different")

def test_empty(tmp_path):
    assert Index(tmp_path/"empty.db","test").search([1,0])==[]
