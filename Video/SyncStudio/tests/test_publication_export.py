from __future__ import annotations
import csv, json, tempfile, unittest, sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_export import (compose_publication, export_publication, suggest_xy_crop,
                                check_fluo_mp4_clock, orient_bf, load_preset_times)
from movie_timing import inspect_mp4_timing
from sync_core import read_bf_log, Anchor, build_mapping, mapping_rows
from media_engine import VideoReader, ViewSettings
ROOT=Path(__file__).resolve().parents[1]

class PublicationTests(unittest.TestCase):
    def test_preset_clocks(self):
        for a,end in [('T2',58.515727043151855),('T3',58.51575708389282)]:
            t=load_preset_times(ROOT/'timestamps'/f'{a}_volume_times.csv')
            raw=np.array((ROOT/'timestamps'/f'{a}_camera_ch1_timestamps.txt').read_text().split(),float)
            np.testing.assert_array_equal(t,(raw[6::15]-raw[6])/1e6)
            self.assertEqual(t[-1],end)
    def test_optional_experimental_log_binding(self):
        logs=[(ROOT/'inputs/T2/brightfield_log.csv',14816),
              (ROOT/'inputs/T3/brightfield_log.csv',25276)]
        if not all(path.exists() for path,n in logs):
            self.skipTest('Original experimental BF logs are not distributed in this source package')
        for path,n in logs:
            self.assertEqual(len(read_bf_log(path).bind(n)),n)
    def test_geometry_unchanged_fluo_and_bf_orientation(self):
        f=np.arange(40*60*3,dtype=np.uint8).reshape(40,60,3);b=np.arange(30*20*3,dtype=np.uint8).reshape(30,20,3)
        s=ViewSettings(crop=(2,2,20,20),scale=3,dx=90,dy=90,rotation=90,flip_x=True,bf_gain=4,fluo_gain=4)
        out=compose_publication(f,b,s,.5,True)
        np.testing.assert_array_equal(out[:40,:60],f)
        np.testing.assert_array_equal(orient_bf(b,s),np.rot90(b[:,::-1]))
        self.assertEqual(suggest_xy_crop(1920,1700),(70,70,1552,1331))
        self.assertIsNone(suggest_xy_crop(100,100))
    def test_extend_affine_opt_in(self):
        bf=np.arange(80)/80;ft=np.arange(10)*.08
        a=[Anchor(1,14),Anchor(8,59)]
        r=build_mapping(10,bf,a,'affine',ft);self.assertFalse(r.valid[0]);self.assertFalse(r.valid[-1])
        r=build_mapping(10,bf,a,'affine',ft,extend_affine=True);self.assertTrue(r.valid.all());self.assertTrue(r.diagnostics['extrapolation'])
    def test_600_frame_real_clock_and_size_cap(self):
        # Real acquisition timestamps with synthetic tiny movies. No biological image claims.
        ft=load_preset_times(ROOT/'timestamps/T2_volume_times.csv'); n=600
        bt=np.arange(5000)/80.; r=build_mapping(n,bt,[Anchor(0,100),Anchor(300,2444),Anchor(599,4781)],'affine',ft)
        self.assertTrue(r.valid.all())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bp=root/'bf.avi';fp=root/'fluo.avi';log=root/'bf.csv'; size=(96,64)
            # All frames are small but contain changing patterns, no temporal interpolation.
            rng=np.random.default_rng(12); bf=cv2.VideoWriter(str(bp),cv2.VideoWriter_fourcc(*'FFV1'),80,(40,32));fl=cv2.VideoWriter(str(fp),cv2.VideoWriter_fourcc(*'FFV1'),10,size)
            self.assertTrue(bf.isOpened() and fl.isOpened())
            for i in range(len(bt)):
                im=np.full((32,40,3),i%256,np.uint8);im[:,i%40]=255;bf.write(im)
            for i in range(n):fl.write(rng.integers(0,256,(64,96,3),dtype=np.uint8))
            bf.release();fl.release()
            with log.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['frame','timestamp','stageX[pulse]','velocity[μm/s]']);w.writerows((i+1,float(t),i,0) for i,t in enumerate(bt))
            session={'timing':{'bf_clock_source':'log','bf_log_input_path':str(log)},'video_metadata':{'bf':{'frame_count':len(bt)}}}
            rows=mapping_rows(r,bt,ft);out=root/'out'
            result=export_publication(bp,fp,out,rows,ViewSettings(crop=(0,0,60,40)),session,compressed_width=128,max_mb=1)
            self.assertTrue(result['complete']);self.assertFalse((out/'INCOMPLETE.txt').exists())
            self.assertLessEqual((out/'combined_submission.mp4').stat().st_size,1_000_000)
            for name in ['combined_lossless_RGB.mp4','combined_submission.mp4']:
                info=inspect_mp4_timing(out/name);self.assertEqual(info['sample_count'],n)
                np.testing.assert_allclose(info['pts_s'],ft,atol=.51e-6,rtol=0)
            # Verify every composed RGB master frame against independent sequential reads.
            with VideoReader(bp) as br,VideoReader(fp) as fr,VideoReader(out/'combined_lossless_RGB.mp4') as mr:
                for i in range(n): np.testing.assert_array_equal(mr.read(i),compose_publication(fr.read(i),br.read(int(r.bf_index[i])),ViewSettings()))
            with (out/'tracking_log_aligned.csv').open(encoding='utf-8-sig') as f: logrows=list(csv.DictReader(f))
            self.assertGreater(len(logrows),n); self.assertGreaterEqual(float(logrows[0]['fluorescence_aligned_s']),0)
            self.assertLessEqual(float(logrows[-1]['fluorescence_aligned_s']),ft[-1])
            with (out/'frame_map.csv').open(encoding='utf-8-sig') as f: self.assertEqual(len(list(csv.DictReader(f))),n)
            self.assertLess(check_fluo_mp4_clock(out/'combined_submission.mp4',ft),1e-6)
    def test_invalid_full_mapping_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'out'; rows=[{'fluo_index0':0,'valid':False},{'fluo_index0':1,'bf_index0':1,'valid':True}]
            with self.assertRaises(ValueError):export_publication('notfound','notfound',out,rows,ViewSettings(),{})
            self.assertFalse(out.exists())
if __name__=='__main__':unittest.main()
