import spacy

class QueryAnalyzer:
    def __init__(self):
        # Load a lightweight spaCy model for fast English language processing
        # Fail loudly: if the model were missing, both scores would silently be
        # 0.0 and every query would be routed to OP-RAG.
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError as exc:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

    def calculate_semantic_density(self, query: str) -> float:
        """
        Compute semantic density as a percentage (number of entities / number of valid words)
        """
        if not self.nlp or not query.strip():
            return 0.0

        doc = self.nlp(query)
        entities = doc.ents
        num_entities = len(entities)

        valid_words = [token for token in doc if not token.is_punct and not token.is_space]
        num_words = len(valid_words)

        if num_words == 0:
            return 0.0

        semantic_density = num_entities / num_words
        return round(semantic_density, 3)

    def calculate_multihop_requirement(self, query: str) -> float:
        """
        Compute multi-hop reasoning requirements.
        """
        if not self.nlp or not query.strip():
            return 0.0

        doc = self.nlp(query.lower())
        
        multihop_indicators = {
            "and", "or", "but", "if", "because", "than", 
            "after", "before", "compare", "difference", "between"
        }
        
        indicator_count = 0
        
        for token in doc:
            if token.text in multihop_indicators or token.dep_ == "cc":
                indicator_count += 1

        k = 2.0
        score = min(indicator_count / k, 1.0)
        return round(score, 3)
    # ------------------------------------------------------------------ #
    # Graded multi-hop features (paper version)
    # ------------------------------------------------------------------ #
    # The thesis score above counts exact indicator words, so it can only be
    # 0, 0.5 or 1 and misses inflected forms ("compared"). The features below
    # use lemmas, part-of-speech tags and the dependency parse, and combine
    # them into a continuous score. The weights are set by hand from what each
    # cue says about the number of reasoning steps; they are not fitted.
    COMPARISON_LEMMAS = {
        "compare", "comparison", "difference", "differ", "versus", "vs", "between",
        "both", "either", "neither", "same", "similar",
    }
    RELATION_PREPS = {"of", "for", "from", "by", "with"}
    CLAUSE_DEPS = {"relcl", "acl", "advcl", "ccomp", "xcomp", "pcomp"}
    MULTIHOP_WEIGHTS = {
        "comparison": 0.6,     # per comparison cue (lemma or comparative tag)
        "choice": 1.0,         # "A or B" between two named entities
        "coordination": 0.3,   # per conjunct joining names or clauses
        "clause": 0.3,         # per embedded clause (relative, adverbial, complement)
        "prep_depth": 0.35,    # per nested prepositional phrase beyond the first
        "possessive": 0.1,     # per possessive ("the director's wife")
        "relation": 0.4,       # per entity described through another ("the coach of X")
        "extra_entity": 0.3,   # per named entity beyond the first
    }

    def extract_features(self, query: str) -> dict:
        """Count the syntactic cues of multi-step questions in ``query``."""
        doc = self.nlp(query)
        words = [t for t in doc if not t.is_punct and not t.is_space]
        comparison = sum(1 for t in words
                         if t.lemma_.lower() in self.COMPARISON_LEMMAS or t.tag_ in {"JJR", "RBR"})
        # conjuncts that join names or clauses ("X and Y", "... and state ..."),
        # not common-noun pairs such as "report and order"
        coordination = sum(1 for t in words if t.dep_ == "conj" and t.pos_ in {"PROPN", "VERB", "AUX"})
        # a common noun described through a named thing: "the coach of the 1963
        # Oklahoma Sooners", "the punter for the Dallas Cowboys"
        relation = 0
        for t in words:
            if t.pos_ == "NOUN":
                for prep in t.children:
                    if prep.dep_ == "prep" and prep.lower_ in self.RELATION_PREPS:
                        if any(x.pos_ == "PROPN" or x.ent_type_ for x in prep.subtree):
                            relation += 1
        clauses = sum(1 for t in words if t.dep_ in self.CLAUSE_DEPS)
        possessive = sum(1 for t in words if t.dep_ == "poss")
        ents = list(doc.ents)
        choice = 0
        for t in words:
            if t.lower_ == "or":
                before = any(e.end <= t.i for e in ents)
                after = any(e.start > t.i for e in ents)
                choice = max(choice, int(before and after))

        def prep_depth(token, depth=0):
            here = depth + (1 if token.dep_ == "prep" else 0)
            return max([here] + [prep_depth(c, here) for c in token.children])

        depth = max((prep_depth(s.root) for s in doc.sents), default=0)
        return {
            "n_words": len(words),
            "n_entities": len(ents),
            "semantic_density": round(len(ents) / len(words), 3) if words else 0.0,
            "comparison": comparison,
            "choice": choice,
            "coordination": coordination,
            "clause": clauses,
            "prep_depth": depth,
            "possessive": possessive,
            "relation": relation,
        }

    def graded_multihop(self, features: dict) -> float:
        """Continuous multi-hop score in [0, 1): 1 - exp(-weighted evidence)."""
        import math

        w = self.MULTIHOP_WEIGHTS
        evidence = (
            w["comparison"] * features["comparison"]
            + w["choice"] * features["choice"]
            + w["coordination"] * features["coordination"]
            + w["clause"] * features["clause"]
            + w["prep_depth"] * max(0, features["prep_depth"] - 1)
            + w["possessive"] * features["possessive"]
            + w["relation"] * features.get("relation", 0)
            + w["extra_entity"] * max(0, features["n_entities"] - 1)
        )
        return round(1.0 - math.exp(-evidence), 4)

    def calculate_graded_multihop(self, query: str) -> float:
        if not query.strip():
            return 0.0
        return self.graded_multihop(self.extract_features(query))
