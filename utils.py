from langchain_core.documents import Document


def simple_clean(txt):
    ret = txt.replace("<br>", "\n")
    ret = ret.replace("<b>", "")
    ret = ret.replace("</b>", "")
    ret = ret.lower()
    return ret


def add_docs_to_collection(texts, collection, prod_id):
    for txt in texts:
        collection.append(
            Document(
                page_content = txt,
                metadata = {"product_id": prod_id}
            )
        )    


def collapse_hyps(hyps):
    ret = []
    prods = set()
    for hyp in hyps:
        if hyp[0].metadata["product_id"] not in prods:
            prods.add(hyp[0].metadata["product_id"])
            ret.append(hyp)
    return ret


def get_hits(hyps, ground_truth, k):
    for hyp in hyps[:min(k, len(hyps))]:
        if hyp[0].metadata["product_id"] in ground_truth:
            return 1
    return 0


def get_reciprocal_rank(hyps, ground_truth):
    for i, hyp in enumerate(hyps):
        if hyp[0].metadata["product_id"] in ground_truth:
            return (1 / (i + 1))
    return 0
