"""Carrega os modelos de triagem e sobrevivência usados nos mapas."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import numpy.random._pickle as numpy_pickle
import pandas as pd


MODEL_DIR = Path(__file__).resolve().parent / "modelos"
MODEL_INPUT_FIELDS = (
    "idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim",
    "gcs", "avpu",
)


class _CompatMT19937(np.random.MT19937):
    """Lê o estado MT19937 salvo no formato usado pelos joblibs fornecidos."""

    def __setstate__(self, state):
        # Os modelos guardam o estado do bit generator dentro de uma tupla.
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
            state = state[0]
        return np.random.MT19937.__setstate__(self, state)


# O formato legado identifica o bit generator pelo nome da classe.
_CompatMT19937.__name__ = "MT19937"


def _load_joblib_compatibly(path):
    """Carrega os modelos mesmo com o formato RNG serializado em NumPy recente."""
    original_bit_generator_ctor = numpy_pickle.__bit_generator_ctor
    original_generator_ctor = numpy_pickle.__generator_ctor
    original_randomstate_ctor = numpy_pickle.__randomstate_ctor

    def bit_generator_ctor(name="MT19937"):
        if isinstance(name, np.random.BitGenerator):
            return name
        if isinstance(name, type) and issubclass(name, np.random.BitGenerator):
            return _CompatMT19937() if name is np.random.MT19937 else name()
        if name == "MT19937":
            return _CompatMT19937()
        return original_bit_generator_ctor(name)

    def generator_ctor(name="MT19937", bit_generator_ctor=bit_generator_ctor):
        return np.random.Generator(bit_generator_ctor(name))

    def randomstate_ctor(name="MT19937", bit_generator_ctor=bit_generator_ctor):
        return np.random.RandomState(bit_generator_ctor(name))

    numpy_pickle.__bit_generator_ctor = bit_generator_ctor
    numpy_pickle.__generator_ctor = generator_ctor
    numpy_pickle.__randomstate_ctor = randomstate_ctor
    try:
        return joblib.load(path)
    finally:
        numpy_pickle.__bit_generator_ctor = original_bit_generator_ctor
        numpy_pickle.__generator_ctor = original_generator_ctor
        numpy_pickle.__randomstate_ctor = original_randomstate_ctor


@lru_cache(maxsize=1)
def _load_models():
    classifier_path = MODEL_DIR / "classificador.joblib"
    regressor_path = MODEL_DIR / "regressor.joblib"
    for path in (classifier_path, regressor_path):
        if not path.is_file():
            raise FileNotFoundError(f"Modelo necessário não encontrado: {path}")

    try:
        classifier = _load_joblib_compatibly(classifier_path)
        regressor = _load_joblib_compatibly(regressor_path)
    except Exception as exc:
        raise RuntimeError(f"Não foi possível carregar os modelos em {MODEL_DIR}") from exc

    classifier_features = list(classifier.feature_names_in_)
    regressor_features = list(regressor.feature_names_in_)
    if classifier_features != regressor_features:
        raise ValueError("Classificador e regressor esperam features em ordens diferentes.")
    missing = set(classifier_features) - set(MODEL_INPUT_FIELDS)
    if missing:
        raise ValueError(f"Features dos modelos ausentes nos sinais lidos: {sorted(missing)}")
    return classifier, regressor, classifier_features


def predict_victim(signals):
    """Retorna (tri, sobr) a partir da lista lida pelo explorador.

    `signals` tem o id sequencial na primeira posição, seguido pelos 12 campos
    clínicos na ordem de `MODEL_INPUT_FIELDS`.
    """
    if not isinstance(signals, (list, tuple)) or len(signals) < len(MODEL_INPUT_FIELDS) + 1:
        raise ValueError("Sinais vitais incompletos para calcular tri e sobr.")

    values = dict(zip(MODEL_INPUT_FIELDS, signals[1:]))
    classifier, regressor, features = _load_models()
    model_input = pd.DataFrame(
        [{name: values[name] for name in features}],
        columns=features,
    )
    tri = int(classifier.predict(model_input)[0])
    sobr = float(regressor.predict(model_input)[0])
    return tri, sobr
