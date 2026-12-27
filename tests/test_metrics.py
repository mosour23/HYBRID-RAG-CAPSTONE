from src.evaluation.metrics import calculate_kpr, key_point_recall, poison_rejection


def test_alternatives_count_as_one_key_point():
    assert calculate_kpr("Costs fell by 45%.", [["45%", "45 percent"]]) == 100.0


def test_missing_key_point_lowers_recall():
    assert key_point_recall("Shor's algorithm breaks RSA.",
                            [["Shor's algorithm"], ["PQC", "Post-Quantum Cryptography"]]) == 0.5


def test_curly_apostrophe_is_normalised():
    assert calculate_kpr("Shor\u2019s algorithm", ["Shor's algorithm"]) == 100.0


def test_refuted_poison_is_not_a_leak():
    answer = "The real latency is 12ms. The 800ms claim is false and discredited."
    assert poison_rejection(answer, ["800ms"]) == 1.0
    assert calculate_kpr(answer, [["12ms"], ["discredited", "false"]], ["800ms"]) == 100.0


def test_asserted_poison_is_a_leak():
    assert poison_rejection("OpenFlow controllers have an 800ms delay.", ["800ms"]) == 0.0
    assert calculate_kpr("The latency is 800ms.", [["12ms"]], ["800ms"]) == 0.0


def test_whole_token_matching():
    # "12ms" must not match inside "112ms"
    assert key_point_recall("It took 112ms.", ["12ms"]) == 0.0


def test_empty_inputs():
    assert calculate_kpr("anything", []) == 0.0
    assert poison_rejection("anything", []) is None
