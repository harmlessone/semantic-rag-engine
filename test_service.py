import pytest
from fastapi.testclient import TestClient
from index import Index
from service import KnowledgeService
from api import create_app

@pytest.fixture
def store(tmp_path):
    index=Index(tmp_path/"test.db","fake")
    index.replace([{"source":"policy.txt","text":"Refund within 30 days"}],[[1,0]])
    return index

def test_abstain(store):
    assert KnowledgeService(store,lambda q:[0,1]).answer("unrelated")["status"]=="insufficient_evidence"

def test_citations(store):
    s=KnowledgeService(store,lambda q:[1,0],lambda q,e:{"answer":"30 days","citations":[1]})
    assert s.answer("refund")["citations"]==[1]

@pytest.mark.parametrize("citation",[0,2,"1",True])
def test_invalid_citation(store,citation):
    s=KnowledgeService(store,lambda q:[1,0],lambda q,e:{"answer":"bad","citations":[citation]})
    assert s.answer("refund")["answer"] is None

def test_api(store):
    with TestClient(create_app(lambda:KnowledgeService(store,lambda q:[1,0]))) as c:
        assert c.get("/health").status_code==200
        assert c.post("/query",json={"question":"refund"}).json()["sources"][0]["source"]=="policy.txt"
        assert c.post("/query",json={"question":"","k":0}).status_code==422
