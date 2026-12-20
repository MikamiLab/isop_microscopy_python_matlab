"""Timestamp plan and MP4 sample-table verification, reused from Movie Studio v3."""
from __future__ import annotations
from pathlib import Path
import math, struct
import numpy as np

def timestamp_plan(times, indices=None, playback_speed=1.0):
    times=np.asarray(times,dtype=np.float64)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)):
        raise ValueError("Expected a finite one-dimensional volume timestamp array.")
    if abs(float(times[0])) > 1e-8 or (len(times)>1 and np.any(np.diff(times)<=0)):
        raise ValueError("Volume times must start at zero and be strictly increasing.")
    if not math.isfinite(float(playback_speed)) or playback_speed<=0:
        raise ValueError("Playback speed must be positive and finite.")
    values=list(range(len(times))) if indices is None else list(indices)
    if not values or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in values):
        raise ValueError("A nonempty sequence of integer volume indices is required.")
    idx=np.asarray(values,dtype=np.int64)
    if idx[0]<0 or idx[-1]>=len(times) or (len(idx)>1 and np.any(np.diff(idx)!=1)):
        raise ValueError("Movie frames must be a contiguous, increasing range within the recording.")
    pts=np.rint((times[idx]-times[idx[0]])/playback_speed*1_000_000).astype(np.int64)
    if len(pts)>1 and np.any(np.diff(pts)<=0):
        raise ValueError("Playback speed collapses distinct frames at the 1-us movie time resolution.")
    if idx[-1]+1 < len(times):
        hold=float(times[idx[-1]+1]-times[idx[-1]])/playback_speed
        hold_basis="next source-volume timestamp interval"
    elif len(times)>1:
        hold=float(np.median(np.diff(times)))/playback_speed
        hold_basis="median source-volume interval; display hold, not measured acquisition end"
    else:
        raise ValueError("At least two source timestamps are needed to determine a final display hold.")
    hold_us=max(1,int(round(hold*1_000_000)))
    durations=np.concatenate([np.diff(pts),[hold_us]]).astype(np.int64)
    return {"indices":idx,"pts_us":pts,"durations_us":durations,
            "source_times_s":times[idx],"last_hold_basis":hold_basis,
            "duration_s":float((pts[-1]+hold_us)/1_000_000),
            "playback_speed":float(playback_speed),
            "max_timestamp_rounding_error_s":float(np.max(np.abs(
                pts/1_000_000-(times[idx]-times[idx[0]])/playback_speed)))}


def _boxes(blob,start=0,end=None):
    end=len(blob) if end is None else end
    pos=start
    while pos<end:
        if end-pos<8:
            raise ValueError("Truncated MP4 metadata box.")
        size,kind=struct.unpack_from(">I4s",blob,pos)
        header=8
        if size==1:
            if end-pos<16: raise ValueError("Truncated extended MP4 box.")
            size=struct.unpack_from(">Q",blob,pos+8)[0];header=16
        elif size==0:
            size=end-pos
        if size<header or pos+size>end:
            raise ValueError("Invalid MP4 metadata box length.")
        yield kind,pos+header,pos+size
        pos+=size


def _child(blob,kind):
    matches=[blob[a:b] for k,a,b in _boxes(blob) if k==kind]
    if len(matches)!=1:
        raise ValueError(f"Expected one MP4 {kind!r} box, found {len(matches)}.")
    return matches[0]


def inspect_mp4_timing(path, maximum_samples=10_000_000):
    """Read moov timing tables without FFprobe or loading encoded image bytes.

The exporter disables B frames; composition offsets and edits must not change
the decoded start times. Timing is reconstructed from the stored sample table,
not merely assumed from the FFmpeg command or input timestamps.
"""
    path=Path(path);file_size=path.stat().st_size;moov=None
    with path.open("rb") as f:
        while f.tell()<file_size:
            position=f.tell();head=f.read(8)
            if len(head)!=8: raise ValueError("Incomplete MP4 box header.")
            size,kind=struct.unpack(">I4s",head);header=8
            if size==1:
                extended=f.read(8)
                if len(extended)!=8:raise ValueError("Incomplete MP4 extended header.")
                size=struct.unpack(">Q",extended)[0];header=16
            elif size==0:size=file_size-position
            if size<header or position+size>file_size:raise ValueError("Invalid MP4 box size.")
            if kind==b"moov":
                if size>32*1024*1024:raise ValueError("MP4 metadata unexpectedly exceeds 32 MiB.")
                moov=f.read(size-header);break
            f.seek(position+size)
    if moov is None:raise ValueError("MP4 has no completed moov metadata.")
    videos=[]
    for kind,a,b in _boxes(moov):
        if kind!=b"trak":continue
        track=moov[a:b];mdia=_child(track,b"mdia");hdlr=_child(mdia,b"hdlr")
        if len(hdlr)<12 or hdlr[8:12]!=b"vide":continue
        mdhd=_child(mdia,b"mdhd")
        if not mdhd:raise ValueError("Empty MP4 media header.")
        offset=12 if mdhd[0]==0 else 20 if mdhd[0]==1 else None
        if offset is None or len(mdhd)<offset+8:raise ValueError("Invalid MP4 media header version.")
        timescale=struct.unpack_from(">I",mdhd,offset)[0]
        if not timescale:raise ValueError("MP4 time scale is zero.")
        stbl=_child(_child(mdia,b"minf"),b"stbl")
        stsd=_child(stbl,b"stsd")
        descriptions=list(_boxes(stsd,start=8))
        if len(descriptions)!=1 or descriptions[0][0] not in (b"avc1",b"avc3"):
            raise ValueError("Expected a single H.264 video sample description.")
        _,sd_start,sd_end=descriptions[0]
        sample_description=stsd[sd_start:sd_end]
        if len(sample_description)<78:
            raise ValueError("Truncated H.264 sample description.")
        avcc=_child(sample_description[78:],b"avcC")
        if len(avcc)<4 or avcc[0]!=1:
            raise ValueError("Invalid AVC decoder configuration.")
        width,height=struct.unpack_from(">HH",sample_description,24)
        table=_child(stbl,b"stts")
        entries=struct.unpack_from(">I",table,4)[0]
        if len(table)!=8+entries*8:raise ValueError("Invalid MP4 time-to-sample table.")
        pairs=[struct.unpack_from(">II",table,8+8*i) for i in range(entries)]
        count=sum(n for n,delta in pairs)
        if not 0<count<=maximum_samples or any(delta==0 for _,delta in pairs):
            raise ValueError("MP4 sample count/duration is invalid.")
        stsz=_child(stbl,b"stsz")
        if len(stsz)<12 or struct.unpack_from(">I",stsz,8)[0]!=count:
            raise ValueError("MP4 frame count disagrees with its timing table.")
        for key,c,d in _boxes(stbl):
            if key==b"ctts":
                ctts=stbl[c:d];n=struct.unpack_from(">I",ctts,4)[0]
                if len(ctts)!=8+8*n or any(struct.unpack_from(">I",ctts,12+8*i)[0] for i in range(n)):
                    raise ValueError("Unexpected nonzero MP4 composition offsets.")
        for key,c,d in _boxes(track):
            if key==b"edts":
                elst=_child(track[c:d],b"elst");n=struct.unpack_from(">I",elst,4)[0]
                stride=12 if elst[0]==0 else 20
                if len(elst)!=8+n*stride:raise ValueError("Invalid MP4 edit list.")
                if n!=1:raise ValueError("Unexpected multiple MP4 presentation edits.")
                media_time=struct.unpack_from(">i" if elst[0]==0 else ">q",elst,12 if elst[0]==0 else 16)[0]
                if media_time!=0:raise ValueError("Unexpected MP4 presentation time shift.")
        durations=np.concatenate([np.full(n,delta,dtype=np.int64) for n,delta in pairs])
        pts=np.concatenate([[0],np.cumsum(durations[:-1],dtype=np.int64)])
        videos.append({"sample_count":int(count),"timescale":int(timescale),
                       "avc_profile_idc":int(avcc[1]),"avc_level_idc":int(avcc[3]),
                       "width":int(width),"height":int(height),
                       "pts_s":pts/timescale,"durations_s":durations/timescale,
                       "duration_s":float(durations.sum()/timescale)})
    if len(videos)!=1:raise ValueError("Expected exactly one video track.")
    return videos[0]


