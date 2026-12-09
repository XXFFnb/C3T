"""Synthetic regression checks. No project dataset, historical output or checkpoint is opened."""
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cub_heldout_polarity.common import read, sha, write
from .distribution import position_statistics
from .inputs import ARMS, KS, SCHEMA, SEEDS, pool_prefix
from .math import METRICS, RESIDUALS, check, endpoint_cache, geometry, image_geometry
from .run import CORE_FILES, analyze, open_tables
from .summarize import publish, report, summarize_pairs, validate_tables, verify_completion


class AuditChecks(unittest.TestCase):
    def test_projection_and_cache(self):
        check()
        e, f, g = np.eye(3)
        # Signed directions differ and the off-diagonal cosines are not exchangeable.
        w = np.array([e*0, e, f, (e+g)/np.sqrt(2)])[:, None, :]
        proxy = np.array([[0], [1], [1], [1]], dtype=np.int8)
        cache = endpoint_cache(w, proxy)
        common = (1, 2, 3)
        order = [2, 0, 1]
        a = image_geometry(cache(0, 0, common), e, order)
        b = image_geometry(cache(0, 0, common), -e)
        self.assertEqual((cache.cache_info().hits, cache.cache_info().misses), (1, 1))
        self.assertEqual(a['rho'], b['rho'])
        self.assertNotEqual(a['worst_signed'], b['worst_signed'])
        self.assertNotEqual(a['gap'], b['gap'])
        direct = geometry(w[[3, 1, 2], 0], e)
        np.testing.assert_allclose(a['pair_cos'], direct['pair_cos'], atol=1e-13)
        np.testing.assert_allclose([a[k] for k in METRICS], [direct[k] for k in METRICS], atol=1e-12)
        other = endpoint_cache(np.concatenate([w[:1], np.repeat(w[1:2], 3, axis=0)]), proxy)
        self.assertAlmostEqual(image_geometry(other(0, 0, common), -e)['rho'], 1.)
        self.assertIsNone(image_geometry(cache(0, 0, common), None)['gap'])
        with self.assertRaises(ArithmeticError):
            image_geometry(cache(0, 0, common), [np.nan, 0, 0])

    def test_pool_byte_range_and_membership(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'toy.npy'
            values = np.arange(4*512, dtype='<f4').reshape(4, 512)
            np.save(path, values)
            members = [dict(image_id=str(i), image_sha256='hash'+str(i)) for i in range(4)]
            receipt = dict(images=4, sha256=sha(path), identity=dict(
                image_ids=[r['image_id'] for r in members], image_sha256=[r['image_sha256'] for r in members]))
            with patch('numpy.memmap', wraps=np.memmap) as mapped:
                result, audit = pool_prefix(path, receipt, members[:2], members[2:], load_features=False)
                self.assertIsNone(result)
                mapped.assert_not_called()
                self.assertEqual(audit['features']['VAL_rows'], 0)
                result, audit = pool_prefix(path, receipt, members[:2], members[2:], load_features=True)
                self.assertEqual(mapped.call_args.kwargs['shape'], (2, 512))
                self.assertEqual(mapped.call_args.kwargs['mode'], 'r')
                offset = mapped.call_args.kwargs['offset']
                self.assertEqual(audit['features']['bytes_half_open'], [offset, offset+2*512*4])
                self.assertEqual(audit['integrity']['bytes'], offset+4*512*4)
                np.testing.assert_array_equal(result, values[:2])
                with self.assertRaises(RuntimeError):
                    pool_prefix(path, receipt, members[:2], members[2:][::-1], load_features=True)
                with path.open('ab') as stream:
                    stream.write(b'unknown row')
                with self.assertRaises(RuntimeError):
                    pool_prefix(path, receipt, members[:2], members[2:], load_features=True)
                self.assertEqual(mapped.call_count, 1)

    def test_independent_qp_reference(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(2026)
        for n in (2, 3, 5, 10):
            u = rng.normal(size=(n, 32))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            gram = u @ u.T
            reference = minimize(lambda a: .5*a @ gram @ a, np.full(n, 1/n),
                                 jac=lambda a: gram @ a, method='SLSQP', bounds=[(0, 1)]*n,
                                 constraints=[dict(type='eq', fun=lambda a: a.sum()-1,
                                                   jac=lambda a: np.ones_like(a))],
                                 options={'ftol': 1e-14, 'maxiter': 300})
            self.assertTrue(reference.success, reference.message)
            self.assertAlmostEqual(geometry(u, u[0])['rho'], np.linalg.norm(reference.x @ u), places=9)
        e, f = np.eye(2)
        near_opposite = -e + 1e-9*f
        near_opposite /= np.linalg.norm(near_opposite)
        result = geometry([e, near_opposite], f)
        self.assertAlmostEqual(result['rho'], np.linalg.norm(e+near_opposite)/2., delta=1e-13)
        self.assertLessEqual(result['rho_dual_gap'], 1e-10)

    def test_inclusive_thresholds_and_quantiles(self):
        values = np.array([[0., -1., 1.], [.1, 0., .1], [.2, .1, .1], [1., .25, .75]])[:,None,:]
        stats, = position_statistics(values)
        self.assertEqual([stats[s] for s in ('worst_signed_le_0_count','rho_le_0p1_count','rho_le_0p2_count')],
                         [2, 2, 3])
        self.assertEqual(stats['rho_le_0p2'], .75)
        self.assertAlmostEqual(stats['rho_p25'], .075)
        self.assertAlmostEqual(stats['gap_p50'], .425)
        empty, = position_statistics(values[:0])
        self.assertIsNone(empty['worst_signed_le_0'])
        self.assertIsNone(empty['rho_p50'])
        self.assertEqual(empty['rho_le_0p1_count'], 0)
        image_a, = position_statistics(values[:1])
        image_b, = position_statistics(values[1:])
        self.assertAlmostEqual((image_a['rho_le_0p1'] + image_b['rho_le_0p1'])/2, 2/3)
        self.assertEqual(stats['rho_le_0p1'], 1/2)

    def test_image_pairing_to_report(self):
        ids = [f'toy-{i}' for i in range(5)]
        val = [dict(image_id=image, class_id=0) for image in ids]
        proxy = np.ones((12, 5), dtype=np.int8)
        proxy[0] = 0
        proxy[:, 1] = 0
        reliable = np.ones_like(proxy, dtype=bool)
        reliable[0, 2] = False
        with TemporaryDirectory() as directory:
            out = Path(directory)
            counts, cache = {}, {}
            maxima = dict.fromkeys(RESIDUALS, 0.)
            with ExitStack() as stack:
                writers = open_tables(out, stack)
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    saved, models = {}, []
                    for arm, correct in zip(ARMS, [[0,1,0,1,1],[1,0,0,1,1],[0,1,1,0,1]]):
                        logits = np.tile(np.arange(12, 0, -1, dtype='d'), (5,1))
                        logits[1, 1:4] = logits[1, [3,1,2]]
                        logits[:, 0] = np.where(correct, 14, 5)
                        saved[f'seed{seed}_{arm}'] = logits
                        w = rng.normal(size=(12,5,32))
                        delta = rng.normal(size=(5,5,32))
                        if arm == 'M':
                            w[1, 3] = w[0, 3]
                            delta[0, 4] = 0.
                            delta[-1] = 0.
                        models.append((w, delta))
                    cache.update(analyze(out, seed, val, proxy, reliable, saved, models, writers, counts, maxima))
            df = pd.read_csv(out/'per_image_geometry.csv', dtype={'n':str, 'image':str})
            pooled = pd.read_csv(out/'per_seed_position_distribution.csv')
            with (out/'per_concept_geometry.csv').open() as stream:
                concepts = list(csv.DictReader(stream))
            self.assertEqual(len(concepts), len(SEEDS)*len(val)*len(KS)*len(ARMS)*proxy.shape[1])
            r = next(r for r in concepts if (r['image'],r['arm'],r['concept'],r['K']) == ('toy-0','M','4','3'))
            self.assertEqual((r['status'], r['gap'], r['worst_signed']), ('zero_context', '', ''))
            self.assertGreater(float(r['rho']), 0)
            self.assertEqual(set(df.D_outcome), {'corrected','worsened','persistent_correct','persistent_error'})
            self.assertTrue(all(c['hits'] > 0 and c['solves'] > 0 for c in cache.values()))
            validate_tables(df, pooled, ids)
            table = summarize_pairs(df)
            row = table[(table.arm == 'D') & (table.K == 3) & (table.n == 'all') &
                        (table.outcome == 'all') & (table.quartile == 'all')].iloc[0]
            strip = df[(df.seed == 0) & (df.K == 3) & (df.n == 'all')].pivot(
                index='image', columns='arm',values='rho_le_0p2')
            self.assertAlmostEqual(row.ft0_rho_le_0p2_delta, (strip.D-strip.B).mean())
            self.assertEqual(row.ft0_eligible_images, 4)
            markdown = report(table, pooled, dict(hull_cache=cache, residual_max=maxima))
            self.assertIn('位置 ρ≤0.2', markdown)
            with self.assertRaises(RuntimeError):
                validate_tables(df.iloc[1:], pooled, ids)
            write(out/'COMPLETE.json', dict(schema=SCHEMA, sha256={}))
            with self.assertRaises(RuntimeError):
                verify_completion(out)
            # Blank stand-ins here exercise the manifest only. All geometry above uses toy inputs.
            for name in CORE_FILES:
                if not (out/name).exists():
                    (out/name).touch()
            (out/'COMPLETE.json').unlink()
            write(out/'COMPLETE.json', dict(schema=SCHEMA, sha256={n:sha(out/n) for n in CORE_FILES}))
            verify_completion(out)
            publish(out, table, markdown)
            for name, digest in read(out/'SUMMARY_COMPLETE.json')['sha256'].items():
                self.assertEqual(sha(out/name), digest)
            with (out/'FT0_B.npz').open('ab') as stream:
                stream.write(b'changed synthetic fixture')
            with self.assertRaises(RuntimeError):
                verify_completion(out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
