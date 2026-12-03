"""Regression tests: NOAA 404 must not silently erase or block full-month processing."""
from __future__ import annotations

import importlib.util
from datetime import date
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from contextlib import redirect_stdout, redirect_stderr
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'Forecast_1d' / 'download_gefs_reforecast.py'
spec = importlib.util.spec_from_file_location('gefs_missing_dates', SCRIPT)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class MissingDateTests(unittest.TestCase):
    def test_url_for_march_first(self):
        url, idx = g.grib_urls(date(2017, 3, 1), 'shtfl_sfc', 'c00', 'Days:1-10')
        self.assertEqual(idx, 'https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/2017/2017030100/c00/Days%3A1-10/shtfl_sfc_2017030100_c00.grib2.idx')

    def test_404_has_full_context(self):
        def fake_text(url):
            raise HTTPError(url, 404, 'Not Found', None, None)
        with patch.object(g, 'request_text', side_effect=fake_text), \
             patch.object(g, 'remote_size', side_effect=lambda url: (_ for _ in ()).throw(HTTPError(url,404,'Not Found',None,None))):
            with self.assertRaises(g.MissingGEFSObject) as caught:
                g.plan_download(date(2017,3,1), 'c00', [1], ('shtfl_sfc',))
        self.assertEqual(caught.exception.issue, date(2017,3,1))
        self.assertEqual(caught.exception.variable, 'shtfl_sfc')
        self.assertIn('2017030100', caught.exception.url)

    def test_inspection_moves_to_next_issue_after_noaa_404(self):
        with TemporaryDirectory() as tmp:
            processed = str(Path(tmp)/'processed')
            calls = []
            def fake_plan(issue, member, days, variables):
                calls.append(issue)
                if issue.day == 1:
                    raise g.MissingGEFSObject(issue, member, 'shtfl_sfc',
                                              'Days:1-10', 'https://noaa.test/missing')
                return [{'variable':'shtfl_sfc', 'segment':'Days:1-10',
                         'rows':[1,2], 'download_bytes':120}]
            capture=io.StringIO()
            with patch.object(g, 'plan_download', side_effect=fake_plan), redirect_stdout(capture):
                result=g.main(['--month','2017-03','--members','c00',
                               '--max-issues','2','--processed',processed])
            self.assertEqual(result,0)
            self.assertEqual(calls,[date(2017,3,1),date(2017,3,2)])
            self.assertIn('AVAILABLE complete sample: 2017-03-02',capture.getvalue())
            manifest=Path(processed)/'availability'/'GEFSv12_2017-03.json'
            saved=json.loads(manifest.read_text())
            self.assertEqual(saved['items']['2017-03-01:c00']['status'],'noaa_404')

    def test_month_execute_reports_missing_and_does_not_attempt_download(self):
        with TemporaryDirectory() as tmp:
            processed = str(Path(tmp)/'processed')
            def missing(issue, member, *_):
                raise g.MissingGEFSObject(issue, member, 'shtfl_sfc',
                                          'Days:1-10', 'https://noaa.test/missing')
            with patch.object(g,'plan_download',side_effect=missing), \
                 patch.object(g,'run_download') as download, \
                 redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                rc=g.main(['--month','2017-03','--members','c00',
                           '--max-issues','2','--processed',processed,'--execute'])
            self.assertEqual(rc,2)  # explicit INCOMPLETE month, not silent success
            download.assert_not_called()
            d=json.loads((Path(processed)/'availability'/'GEFSv12_2017-03.json').read_text())
            self.assertEqual(len(d['items']),2)

    def test_known_working_day_can_be_selected(self):
        with TemporaryDirectory() as tmp:
            calls=[]
            def fake_plan(issue,*args):
                calls.append(issue)
                return [{'variable':'shtfl_sfc','segment':'Days:1-10',
                         'rows':[1], 'download_bytes':50}]
            with patch.object(g,'plan_download',side_effect=fake_plan),redirect_stdout(io.StringIO()):
                rc=g.main(['--month','2017-03','--members','c00',
                           '--start-day','14','--max-issues','1','--processed',tmp])
            self.assertEqual(rc,0)
            self.assertEqual(calls,[date(2017,3,14)])

    def test_5xx_does_not_become_missing(self):
        def fake_text(url):
            raise HTTPError(url,503,'Unavailable',None,None)
        with patch.object(g, 'request_text',side_effect=fake_text):
            with self.assertRaisesRegex(RuntimeError, '503'):
                g.plan_download(date(2017,3,1),'c00',[1],('shtfl_sfc',))


    def test_missing_index_but_existing_grib_is_not_skipped(self):
        def missing_index(url):
            raise HTTPError(url, 404, 'Not Found', None, None)
        with patch.object(g, 'request_text', side_effect=missing_index), \
             patch.object(g, 'remote_size', return_value=100):
            with self.assertRaisesRegex(RuntimeError, "GRIB exists but its .idx sidecar"):
                g.plan_download(date(2017,1,1), 'c00', [1], ('shtfl_sfc',))

    def test_noaa_404_can_be_accepted_for_annual_runner_but_remains_reported(self):
        with TemporaryDirectory() as tmp:
            calls=[]
            def missing(issue, member, *_):
                calls.append((issue,member))
                raise g.MissingGEFSObject(issue, member, 'tmp_2m',
                                          'Days:10-16', 'https://noaa.test/missing')
            capture=io.StringIO()
            with patch.object(g, 'plan_download', side_effect=missing), \
                 patch.object(g, 'run_download') as download, \
                 redirect_stdout(capture), redirect_stderr(io.StringIO()):
                rc=g.main(['--month','2017-01','--members','c00,p01',
                           '--max-issues','2','--processed',tmp,'--execute',
                           '--accept-missing-404'])
            self.assertEqual(rc,0)
            self.assertEqual(len(calls),4)
            self.assertIn('INCOMPLETE MONTH',capture.getvalue())
            self.assertIn('2 distinct dates',capture.getvalue())
            download.assert_not_called()
            manifest = Path(tmp)/'availability'/'GEFSv12_2017-01.json'
            entries=json.loads(manifest.read_text())['items']
            self.assertEqual(len(entries),4)
            self.assertTrue(all(v['status']=='noaa_404' for v in entries.values()))

    def test_show_missing_offline_lists_exact_dates(self):
        with TemporaryDirectory() as tmp:
            g._update_availability(tmp, '2017-01', date(2017,1,9), 'p04',
                                   'noaa_404', {'variable':'shtfl_sfc',
                                               'segment':'Days:1-10',
                                               'url':'https://noaa.test/missing'})
            capture=io.StringIO()
            with patch.object(g,'plan_download',side_effect=AssertionError('offline only')), \
                 redirect_stdout(capture):
                rc=g.main(['--month','2017-01','--members','p04',
                           '--show-missing','--processed',tmp])
            self.assertEqual(rc,0)
            self.assertIn('2017-01-09',capture.getvalue())
            self.assertIn('https://noaa.test/missing',capture.getvalue())

    def test_bad_weather_api_error_still_fails_even_with_accept(self):
        with TemporaryDirectory() as tmp:
            with patch.object(g,'plan_download',side_effect=OSError('connection down')), \
                 redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                rc=g.main(['--month','2017-01','--members','c00',
                           '--max-issues','1','--processed',tmp,'--execute',
                           '--accept-missing-404'])
            self.assertEqual(rc,1)



if __name__ == '__main__':
    unittest.main()
