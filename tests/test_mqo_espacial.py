import unittest

import numpy as np
import pandas as pd

from mqo_espacial import household_counts, neighbor_features
from vizinhanca_mqo import PRICE_CAP, refinement_blocks


class VizinhosTest(unittest.TestCase):
    def test_exclui_a_propria_linha_mesmo_com_coordenadas_iguais(self):
        train = pd.DataFrame(
            {"Latitude": [35., 35., 36.], "Longitude": [-120., -120., -119.]},
            index=[23, 11, 29],
        )
        prices = pd.Series([2., 4., 8.], index=[23, 11, 29])
        validation = pd.DataFrame({"Latitude": [36.], "Longitude": [-119.]}, index=[90])
        fit, val = neighbor_features(train, prices, validation, (1,))[1]
        np.testing.assert_allclose(fit[:2], np.log([4., 2.]))
        np.testing.assert_allclose(val, np.log([8.]))
        changed = prices.copy()
        changed.loc[23] = 1000.
        changed_fit, _ = neighbor_features(train, changed, validation, (1,))[1]
        self.assertAlmostEqual(fit[0], changed_fit[0])

    def test_recupera_contagem_de_domicilios_pela_definicao_da_ocupacao(self):
        x = pd.DataFrame({"Population": [100., 322.], "AveOccup": [2., 322. / 126.]})
        np.testing.assert_array_equal(household_counts(x), [50, 126])

    def test_fracao_no_teto_exclui_o_proprio_preco_no_treino(self):
        train = pd.DataFrame({
            "Latitude": 35. + .01 * np.arange(32),
            "Longitude": -120.,
            "MedInc": 4.,
        })
        y = pd.Series(2., index=train.index)
        y.iloc[0] = PRICE_CAP
        val = train.iloc[[0]].set_axis([99])
        bases = tuple(pd.DataFrame({"log_preco_vizinhos_treino": np.log(2.)},
                                    index=x.index) for x in (train, val))
        fit, test = refinement_blocks(train, y, val, bases, ("fracao_teto", "media_sem_teto"))
        self.assertEqual(fit.loc[0, "fracao_vizinhos_teto"], 0.)
        self.assertAlmostEqual(test.loc[99, "fracao_vizinhos_teto"], .1)
        self.assertAlmostEqual(test.loc[99, "log_vizinhos_sem_teto"], np.log(2.))
