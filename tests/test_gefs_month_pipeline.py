"""Offline integration tests for GEFS 0.5-degree Atlantic monthly pipeline."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util
import json
import unittest
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "Forecast_1d" / "download_gefs_reforecast.py"
modspec = importlib.util.spec_from_file_location("gefs_pipeline", SCRIPT)
g = importlib.util.module_from_spec(modspec)
modspec.loader.exec_module(g)


def msg():
    return b"GRIB" + b"\x00\x00\x00\x02" + (32).to_bytes(8, "big") + b"X" * 12 + b"7777"


class GEFSMonthlyTests(unittest.TestCase):
    def test_month_range(self):
        self.assertEqual(len(g._all_issue_dates("2017-03", "")), 31)
        self.assertEqual(len(g._all_issue_dates("2016-02", "")), 29)
        self.assertEqual(g._all_issue_dates(None, "2017-03-14"), [date(2017, 3, 14)])

    def test_members(self):
        self.assertEqual(g._parse_members("c00,p01,p02,p03,p04"), g.MEMBERS)
        with self.assertRaises(ValueError): g._parse_members("c00,p10")

    def test_grid_nodes_on_global_seam(self):
        for resolution in (0.25, 0.5):
            rows, cols = g._global_grid_indices(resolution)
            nlat = int(180 / resolution) + 1
            nlon = int(360 / resolution)
            lat = 90 - np.arange(nlat) * resolution
            lon = np.arange(nlon) * resolution
            self.assertTrue(np.allclose(lat[rows], np.linspace(80, 0, 161)))
            self.assertTrue(np.allclose(lon[cols] % 360, np.linspace(-90,0,181) % 360))
            arr = np.broadcast_to(np.arange(nlon, dtype=np.float32)[None,:], (nlat,nlon))
            atlas = g.crop_global_to_atlantic(arr, resolution)
            self.assertEqual(atlas.shape,(161,181))
            self.assertEqual(atlas[0,-1], 0)
            self.assertEqual(atlas[0,0], nlon - int(90 / resolution))
            with self.assertRaises(ValueError): g.crop_global_to_atlantic(arr[1:],resolution)

    def test_gdal_rewrapped_minus_180_origin(self):
        for resolution in (0.25, 0.5):
            rr, cc = g._global_grid_indices(resolution, -180.)
            self.assertEqual(int(cc[0]), round(90/resolution))
            self.assertEqual(int(cc[-1]), round(180/resolution))
            self.assertTrue(np.allclose(90-np.asarray(rr)*resolution, np.linspace(80,0,161)))
            native = np.broadcast_to(np.arange(round(360/resolution), dtype=np.float32)[None,:],
                                     (round(180/resolution)+1,round(360/resolution)))
            region = g.crop_global_to_atlantic(native,resolution,-180.)
            self.assertEqual(region[0,0],round(90/resolution))
            self.assertEqual(region[0,-1],round(180/resolution))
            with self.assertRaisesRegex(ValueError,'longitude origin'):
                g.crop_global_to_atlantic(native,resolution,90.)

    def test_no_overlap_in_six_hour_flux_selection(self):
        idx = []
        for i,hr in enumerate(range(3,25,3),1):
            a = (hr//6)*6 if hr%6==3 else hr-6
            idx.append({'lead_h':hr, 'parameter':'LHTFL',
                        'raw':f'{i}:{i*100}:d=2017031400:LHTFL:surface:{a}-{hr} hour ave fcst'})
        selected=g.selection_for_days(idx,[1],'lhtfl_sfc','Days:1-10')
        self.assertEqual([x['lead_h'] for x in selected],[6,12,18,24])

    def test_met_selects_only_6h_10m_not_100m(self):
        lines=[]
        i=1
        for h in range(3,25,3):
            for height in (100,10):
                lines.append(f"{i}:{i*100}:d=2017031400:UGRD:{height} m above ground:{h} hour fcst:ENS=low-res ctl")
                i+=1
        rows=[]
        for line in lines:
            parts=line.split(':')
            rows.append({'lead_h':int(parts[5].split()[0]),'parameter':'UGRD', 'raw':line})
        selected=g.selection_for_days(rows,[1],'ugrd_hgt','Days:1-10')
        self.assertEqual([x['lead_h'] for x in selected],[6,12,18,24])
        self.assertTrue(all(':10 m above ground:' in x['raw'] for x in selected))

    def test_derived_dewpoint(self):
        q=np.asarray([0.01], dtype=np.float32)
        p=np.asarray([100000.0],dtype=np.float32)
        td=g.dewpoint_from_q2(q,p)
        self.assertTrue(270 < td[0] < 300)

    def test_project_data_root_follows_project_paths(self):
        import project_paths
        with TemporaryDirectory() as temp, patch.object(project_paths, "DATA_ROOT", Path(temp)):
            self.assertEqual(g.default_data_root(), Path(temp))
            self.assertEqual(g.default_outdir(), Path(temp)/"DATA"/"Forecast_1d"/"GEFS"/"raw")
            self.assertEqual(g.default_processed_dir(), Path(temp)/"DATA"/"Forecast_1d"/"GEFS"/"processed")

    def test_reuse_old_3h_plus_6h_cache_without_http(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            oldhours=list(range(3,25,3))
            raw=folder/"lhtfl_sfc_2017031400_c00_days01-10_h003-024_n08.grib2"
            raw.write_bytes(msg()*len(oldhours))
            (raw.with_suffix(".json")).write_text(json.dumps({
                "hours": oldhours, "source_url": "https://noaa.example/lat.grib2"
            }), encoding="utf-8")
            requested=[6,12,18,24]
            rows=[{"lead_h":h,"size":len(msg()), "start":0,"end":len(msg())-1,
                   "raw":f"+{h}h"} for h in requested]
            spec={"variable":"lhtfl_sfc", "segment":"Days:1-10",
                  "url":"https://noaa.example/lat.grib2", "idx_url":"https://noaa.example/lat.idx",
                  "rows":rows,"download_bytes":len(msg())*len(requested)}
            target=folder/"lhtfl_sfc_2017031400_c00_days01-10_h006-024_n04.grib2"
            self.assertTrue(g._reuse_cached_superset(spec,folder,target,target.with_suffix('.json'),
                                                      '2017031400','c00'))
            self.assertEqual(g.validate_concatenated_grib2(target,4)[0],4)
            self.assertEqual(target.stat().st_size,len(msg())*4)

    def test_end_to_end_region_and_point_values(self):
        with TemporaryDirectory() as temp:
            root=Path(temp); (root/'DATA').mkdir()
            np.ones((161,181),dtype=bool).tofile(root/'DATA'/'mask')
            points=[]
            for n in range(15):
                y=n*7; x=n*10
                points.append(dict(id=f'P{n+1}',grid_y=y,grid_x=x,
                                   lat_deg=80-0.5*y,lon_deg=-90+0.5*x))
            pointspath=root/'points.json'
            pointspath.write_text(json.dumps({'points':points}),encoding='utf-8')
            issue=date(2017,3,14)
            sources=[]; specs=[]
            for variable in g.VARIABLES:
                for segment in ('Days:1-10','Days:10-16'):
                    hours=[]
                    for day in range(1,15):
                        if (day<=10)!=(segment=='Days:1-10'):continue
                        hours.extend(g._six_hourly_flux_hours(day))
                    spec={'variable':variable,'segment':segment,'rows':[{'lead_h':i} for i in hours]}
                    path=root/f'{variable}_{segment.replace(":","_")}.grib2'
                    path.write_bytes(msg()*len(hours))
                    specs.append(spec);sources.append(path)
            def fake_decode(raw, variable, hour, reference):
                assert reference == issue and raw == msg()
                base={'shtfl_sfc': -50.,'lhtfl_sfc':-100.,'pres_sfc':100000.,
                      'ugrd_hgt':10.,'vgrd_hgt':-5.,'tmp_2m':290.,'spfh_2m':0.01}[variable]
                return np.full((161,181),base,dtype=np.float32)
            with patch.object(g,'_decode_grib2_message',side_effect=fake_decode):
                out=g.process_regional_fields(specs,sources,issue,'c00',root/'processed',pointspath,root)
            report=g.verify_regional_file(out,pointspath)
            self.assertEqual(report['issue_date'],'2017-03-14')
            with np.load(out,allow_pickle=False) as data:
                self.assertEqual(data['fields'].shape,(14,161,181,8))
                self.assertEqual(data['points'].shape,(14,15,8))
                self.assertTrue(np.all(data['points'][:,:,0]==-50))
                self.assertTrue(np.all(data['points'][:,:,1]==-100))
                self.assertTrue(np.all(data['points'][:,:,2]==100000))
                self.assertEqual(str(data['dates'][-1]),'2017-03-27')
                self.assertTrue(np.allclose(data['points'][:,:,6],0.01))
            self.assertEqual(g._output_path(root/'processed', issue, 'c00'),out)


if __name__=='__main__':unittest.main()
