import json
from service import build_service
CASES=[("Can I get my money back after buying?","refunds.txt"),("What is the return deadline?","refunds.txt"),("I forgot my password","accounts.txt"),("Where is the recovery link sent?","accounts.txt"),("What hours can I contact support?","support.txt"),("Is help available on Sunday?","support.txt"),("How do I change my subscription tier?","billing.txt"),("What happens if a card payment fails?","billing.txt"),("Can staff access my private documents?","privacy.txt"),("How do I request deletion of personal information?","privacy.txt"),("When will my package arrive?","shipping.txt"),("How do I track an order?","shipping.txt"),("Where are invoices stored?","invoices.txt"),("How do I download a receipt?","invoices.txt"),("Can I invite a teammate?","teams.txt"),("How do I remove a user?","teams.txt"),("What is the weather on Mars?",None),("Who won the world cup in 1998?",None)]
def evaluate(service):
    rows=[]
    for q,expected in CASES:
        r=service.answer(q)
        ids=[x["source"] for x in r["sources"]]
        rows.append({"question":q,"expected":expected,"retrieved":ids,"top1":bool(ids and ids[0]==expected),"hit":expected in ids if expected else not ids})
    positive=[r for r in rows if r["expected"]]
    negative=[r for r in rows if not r["expected"]]
    return {"recall_at_3":sum(r["hit"] for r in positive)/len(positive),"top1_accuracy":sum(r["top1"] for r in positive)/len(positive),"negative_abstention":sum(r["hit"] for r in negative)/len(negative),"cases":rows}
if __name__=="__main__":
    print(json.dumps(evaluate(build_service("vectors.db")),indent=2))
