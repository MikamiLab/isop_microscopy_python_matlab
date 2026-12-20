"""Full-three-view + raw brightfield publication export. No source edits.
Exact fluorescence volume clock; nearest actual BF frames; lossless RGB master
and size-limited H.264 MP4. Approximate event-based registration, not hardware sync.
"""
from __future__ import annotations
import csv, json, math, os, shutil, subprocess, time
from fractions import Fraction
from pathlib import Path
from dataclasses import asdict
import cv2
import numpy as np
from media_engine import (VideoReader, ViewSettings, ExportCancelled, MediaError,
                          _mapping_copy, _write_json, _write_map, _bgr)
from sync_core import read_bf_log
from movie_timing import timestamp_plan, inspect_mp4_timing


def ffmpeg_executable():
    # imageio-ffmpeg is bundled via pip on Windows; no system install required.
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_preset_times(path, expected=600):
    data=read_bf_log(path)
    return data.bind(expected)


def check_fluo_mp4_clock(path, times, tolerance_s=2e-6):
    """The v3 Movie Studio MP4 has no B-frames and verified microsecond PTS."""
    info=inspect_mp4_timing(path,maximum_samples=len(times)+1)
    t=np.asarray(times,float)-float(times[0])
    if info['sample_count']!=len(t):
        raise ValueError('MP4サンプル数と蛍光timestamp数が一致しません。')
    error=float(np.max(np.abs(info['pts_s']-t)))
    if error>tolerance_s:
        raise ValueError(f'MP4 PTSと撮像時刻の差 {error:.6f} s。V3の実測時刻版MP4を確認してください。')
    return error


def suggest_xy_crop(width,height):
    """Verified on T2/T3 v3 Movie5 1920x1700 PNGs; proportional at other sizes.
    Only use for known Movie5 layout. The user must visually confirm.
    """
    if abs(width/height-1920/1700)>.012: return None
    x0,y0,x1,y1=(70,70,1622,1401)
    a,b,c,d=round(x0*width/1920),round(y0*height/1700),round(x1*width/1920),round(y1*height/1700)
    return a,b,c-a,d-b


def orient_bf(bf, settings, use_orientation=True):
    """Flip/rotate whole BF field, without overlay translation, zoom, gain or crop."""
    a=_bgr(bf)
    if not use_orientation: return a
    if settings.flip_x: a=a[:,::-1]
    if settings.flip_y: a=a[::-1,:]
    ang=float(settings.rotation)%360
    for v,k in [(0,0),(90,1),(180,2),(270,3),(360,0)]:
        if abs(ang-v)<1e-8: return np.ascontiguousarray(np.rot90(a,k))
    h,w=a.shape[:2]; center=((w-1)/2,(h-1)/2)
    m=cv2.getRotationMatrix2D(center,ang,1.0)
    ow=math.ceil(w*abs(m[0,0])+h*abs(m[0,1])); oh=math.ceil(w*abs(m[0,1])+h*abs(m[0,0]))
    m[0,2]+=(ow-1)/2-center[0];m[1,2]+=(oh-1)/2-center[1]
    return cv2.warpAffine(a,m,(ow,oh),flags=cv2.INTER_LINEAR,borderValue=(0,0,0))


def compose_publication(fluo,bf,settings, bf_height_fraction=.42, use_orientation=True, layout='compact'):
    """Unchanged full threeview on left; full BF centered vertically on right.
    Compact omits the unused left black area of Movie5; reference canvas retains
    approximately 23:9 aspect ratio with extra black margin on the left.
    """
    f=_bgr(fluo); b=orient_bf(bf,settings,use_orientation)
    h,w=f.shape[:2]; bh=max(2,round(h*float(bf_height_fraction))); bw=max(2,round(b.shape[1]*bh/b.shape[0]))
    if not .15<=bf_height_fraction<=1: raise ValueError('BF height fraction must be 0.15–1.0')
    b=cv2.resize(b,(bw,bh),interpolation=cv2.INTER_AREA if bh<b.shape[0] else cv2.INTER_LINEAR)
    gap=max(2,round(.024*h)); right=max(2,round(.03*h)); content=w+gap+bw+right
    cw=max(content,round(h*23/9)) if layout=='movie5' else content
    if layout not in ('compact','movie5'): raise ValueError('Unknown layout')
    left=cw-content; out=np.zeros((h+h%2,cw+cw%2,3),np.uint8)
    out[:h,left:left+w]=f; y=(h-bh)//2; x=left+w+gap
    out[y:y+bh,x:x+bw]=b
    return out


def export_tracking_log(out, session, rows):
    """All original high-rate rows in the fitted BF time window, not just 600.
    Invert the monotonic fitted mapping, preserve the recorded stage/detection/
    velocity fields as-is. No stage calibration or animal speed inference.
    """
    timing=session.get('timing',{}); path=timing.get('bf_log_input_path','')
    if timing.get('bf_clock_source')!='log' or not path: return None
    if not all(r.get('valid') and 'fluo_acquisition_relative_s' in r for r in rows): return None
    data=read_bf_log(path)
    first=timing.get('first_log_frame_id'); first=int(data.frame_ids[0]) if first is None else int(first)
    start=int(np.searchsorted(data.frame_ids,first)); n=int(session['video_metadata']['bf']['frame_count'])
    bt=data.bind(n,timing.get('first_log_frame_id'))
    want=np.array([r['target_bf_relative_s'] for r in rows],float)
    ft=np.array([r['fluo_acquisition_relative_s'] for r in rows],float)
    if not np.all(np.diff(want)>0): raise ValueError('BF mapping must increase for log extraction')
    keep=np.flatnonzero((bt>=want[0]) & (bt<=want[-1]))
    if not len(keep): raise ValueError('No BF log rows within the fluorescence window')
    raw_path=Path(path)
    with raw_path.open(encoding=data.encoding,newline='') as f: reader=csv.DictReader(f); headers=list(reader.fieldnames); source=list(reader)
    with (out/'tracking_log_aligned.csv').open('w',encoding='utf-8-sig',newline='') as f:
        extra=['bf_index0','bf_frame1','bf_relative_s','fluorescence_aligned_s']
        writer=csv.DictWriter(f,fieldnames=extra+headers);writer.writeheader()
        for i in keep:
            writer.writerow(dict(source[start+int(i)],bf_index0=int(i),bf_frame1=int(i)+1,bf_relative_s=float(bt[i]),fluorescence_aligned_s=float(np.interp(bt[i],want,ft))))
    return {'rows':len(keep),'first_bf_frame1':int(keep[0])+1,'last_bf_frame1':int(keep[-1])+1,'source_log':str(path),'first_fitted_bf_s':float(want[0]),'last_fitted_bf_s':float(want[-1]),'note':'Original high-rate rows within fitted time window; recorded velocity is not recomputed.'}


def _run(cmd, logfile, cancelled):
    with logfile.open('wb') as log:
        p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        while p.poll() is None:
            if cancelled and cancelled():
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                raise ExportCancelled('動画出力を中止しました。元ファイルは変更されていません。')
            time.sleep(.15)
    if p.returncode: raise MediaError('FFmpeg failed: '+logfile.read_text(encoding='utf-8',errors='replace')[-3500:])


def _verify_video(path,plan,shape):
    info=inspect_mp4_timing(path,maximum_samples=len(plan['pts_us'])+1)
    if info['sample_count']!=len(plan['pts_us']) or (info['height'],info['width'])!=shape: raise MediaError('MP4 frame count / dimensions mismatch')
    err=float(np.max(np.abs(info['pts_s']-plan['pts_us']/1e6)))
    durerr=float(np.max(np.abs(info['durations_s']-plan['durations_us']/1e6)))
    if err>1.1e-6 or durerr>1.1e-6: raise MediaError(f'MP4 timing mismatch: {err}, {durerr}')
    return {'frames':info['sample_count'],'width':shape[1],'height':shape[0],'bytes':path.stat().st_size,'duration_s':info['duration_s'],'max_pts_error_s':err,'max_duration_error_s':durerr}


def export_publication(bf_path,fluo_path,outdir,mapping_rows,settings,session, *,
                       bf_height_fraction=.42,use_orientation=True,layout='compact',
                       compressed_width=2300,max_mb=30.,draft=False,draft_start=0,
                       progress=None,cancelled=None,**unused):
    rows,valid=_mapping_copy(mapping_rows)
    if len(valid)!=len(rows) or [int(r['fluo_index0']) for r in rows]!=list(range(len(rows))):
        raise ValueError('投稿版は蛍光の全フレームを対応させてください。対応しないフレームを黙って削除しません。')
    if not all('fluo_acquisition_relative_s' in r for r in rows): raise ValueError('蛍光の実測timestampを適用してください。')
    times=np.array([r['fluo_acquisition_relative_s'] for r in rows],float)
    if not 1<=max_mb<=500 or not 128<=compressed_width<=5000: raise ValueError('Invalid output size')
    start=int(draft_start) if draft else 0; end=min(start+60,len(rows)) if draft else len(rows)
    if not 0<=start<end: raise ValueError('Draft start outside recording')
    selected=rows[start:end]; plan=timestamp_plan(times,list(range(start,end))); count=len(selected)
    out=Path(outdir);out.mkdir(parents=True,exist_ok=False)
    (out/'INCOMPLETE.txt').write_text('Not complete / do not distribute until this marker is removed.\n',encoding='utf-8')
    meta={'format':'SyncStudio publication v2','complete':False,'draft':bool(draft),'source_bf':str(bf_path),'source_fluorescence':str(fluo_path),'layout':layout,'bf_height_fraction':float(bf_height_fraction),'bf_orientation_from_overlay':bool(use_orientation),'master':'RGB H.264 lossless relative to composed decoded frames; not raw fluorescence','time_alignment':'approximate visual events; nearest real BF frame; no temporal interpolation','view_settings':asdict(settings),'mapping_full_frames':len(rows),'output_frames':count,'last_frame_hold':plan['last_hold_basis'],'outputs':{}}
    _write_json(out/'session.json',session);_write_json(out/'export_metadata.json',meta)
    temp=out/'_temporary_png';temp.mkdir()
    def check():
        if cancelled and cancelled(): raise ExportCancelled('Cancelled')
    def tick(n):
        if progress: progress(n,count+3)
    try:
        ff=ffmpeg_executable();meta['ffmpeg']=ff
        with VideoReader(bf_path,cache_mb=16) as br, VideoReader(fluo_path,cache_mb=16) as fr:
            if fr.info['frame_count']!=len(rows): raise ValueError('Fluorescence frame count mismatch')
            for j,r in enumerate(selected):
                check(); img=compose_publication(fr.read(int(r['fluo_index0'])),br.read(int(r['bf_index0'])),settings,bf_height_fraction,use_orientation,layout)
                if j==0:
                    shape=img.shape[:2]; worst=img.nbytes*count*2.5
                    if shutil.disk_usage(out).free<worst: raise MediaError(f'空き容量が不足しています。安全側の目安 {worst/1e9:.1f} GB以上を確保してください。')
                    first=img.copy();cv2.imencode('.png',img)[1].tofile(str(out/'preview_first_frame.png'))
                elif img.shape[:2]!=shape: raise ValueError('Output geometry changed')
                if j==count-1: last=img.copy()
                ok,png=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1]);
                if not ok: raise MediaError('PNG encode failed')
                png.tofile(str(temp/f'frame_{j:06d}.png'));tick(j+1)
                r.update(output_index0=j,output_frame1=j+1,export_status='written',output_pts_s=float(plan['pts_us'][j]/1e6),output_duration_s=float(plan['durations_us'][j]/1e6))
        concat=out/'frames.ffconcat'; lines=['ffconcat version 1.0']
        for j,d in enumerate(plan['durations_us']):lines += [f"file '_temporary_png/frame_{j:06d}.png'",'option framerate 1000000',f'duration {int(d)/1e6:.6f}']
        concat.write_text('\n'.join(lines)+'\n',encoding='ascii')
        nominal=Fraction(1000000,1)/Fraction(str(float(np.median(plan['durations_us'])))); xopt=f'fps={nominal.numerator}/{nominal.denominator}:force-cfr=0'
        bsf=f"setts=duration=if(eq(N\\,{count-1})\\,{int(plan['durations_us'][-1])}\\,DURATION)"
        base=[ff,'-hide_banner','-loglevel','warning','-nostdin','-y','-f','concat','-safe','0','-i',str(concat),'-an','-threads','4']
        timing=['-bf','0','-fps_mode','passthrough','-enc_time_base','1:1000000','-video_track_timescale','1000000','-bsf:v',bsf,'-movflags','+faststart']
        if not draft:
            master=out/'combined_lossless_RGB.mp4'
            cmd=base+['-c:v','libx264rgb','-crf','0','-preset','fast','-pix_fmt','bgr24','-x264-params',xopt]+timing+[str(master)]
            _run(cmd,out/'encode_lossless.log',cancelled); meta['outputs'][master.name]=_verify_video(master,plan,shape)
            with VideoReader(master,cache_mb=0) as rr:
                if not np.array_equal(rr.read(0),first) or not np.array_equal(rr.read(count-1),last): raise MediaError('Lossless RGB decoded pixels differ from composed images')
            tick(count+1)
        # Submission: 2-pass constrained average bitrate, then check actual decimal MB.
        # Keep a safety margin for mux overhead; retry lower bitrate if necessary.
        width=min(shape[1],int(compressed_width));width-=width%2; height=max(2,2*round(shape[0]*width/shape[1]/2))
        final_shape=(height,width); dst=out/('combined_draft.mp4' if draft else 'combined_submission.mp4')
        vf=f'scale={width}:{height}:flags=lanczos:in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p'
        common=base+['-c:v','libx264','-preset','fast','-pix_fmt','yuv420p','-vf',vf,'-colorspace','bt709','-color_primaries','bt709','-color_trc','iec61966-2-1','-color_range','tv','-x264-params',xopt]
        if draft:
            _run(common+['-crf','20']+timing+[str(dst)],out/'encode_draft.log',cancelled)
        else:
            limit=int(max_mb*1_000_000); bitrate=max(16000,int((limit*.91*8)/plan['duration_s']))
            for attempt in range(3):
                check(); stats=str(out/'x264_pass');rate=['-b:v',str(bitrate),'-passlogfile',stats]
                _run(common+rate+['-pass','1','-bf','0','-fps_mode','passthrough','-enc_time_base','1:1000000','-f','null',os.devnull],out/f'encode_pass1_{attempt+1}.log',cancelled)
                _run(common+rate+['-pass','2']+timing+[str(dst)],out/f'encode_pass2_{attempt+1}.log',cancelled)
                if dst.stat().st_size<=limit: break
                bitrate=max(16000,int(bitrate*limit/dst.stat().st_size*.90))
            else: raise MediaError(f'投稿版が{max_mb:g} MBを超えました。出力幅を下げて再試行してください。')
            meta['submission_limit_bytes']=limit;meta['submission_bitrate_target']=bitrate
        meta['outputs'][dst.name]=_verify_video(dst,plan,final_shape);tick(count+2)
        # Verify actual first / final compressed frames can be decoded.
        with VideoReader(dst,cache_mb=0) as rr:
            rr.read(0);rr.read(count-1)
        if not draft:meta['tracking_log']=export_tracking_log(out,session,rows)
        _write_map(out/'frame_map.csv',selected)
        meta['complete']=True;_write_json(out/'export_metadata.json',meta)
        (out/'README_EXPORT.txt').write_text('Fluorescence full three-view pixels are preserved in the lossless RGB master. Brightfield full field is placed on the right; preview gain, crop and translation are NOT applied. Optional flips/rotation are fixed throughout. The original BF input must be the no-timer raw AVI. Synchronization is approximate, based on visual events. Frame_map.csv records selected BF indices, times and MP4 PTS. Tracking log contains all original rows in fitted fluorescence time interval, not a speed analysis.\n',encoding='utf-8')
        shutil.rmtree(temp);concat.unlink(missing_ok=True)
        for p in out.glob('x264_pass*'):p.unlink()
        (out/'INCOMPLETE.txt').unlink();tick(count+3)
        return {'complete':True,'outdir':str(out),'frames':count,'metadata':meta}
    except BaseException as exc:
        meta['complete']=False;meta['error']=str(exc)
        try:_write_json(out/'export_metadata.json',meta);_write_map(out/'frame_map.csv',selected)
        except Exception:pass
        # Keep partial video and log for debugging; release temporary PNG storage.
        shutil.rmtree(temp,ignore_errors=True)
        raise
