# Worm 1 TDE-RICA results

[Worm1_TDE_RICA.mat](Worm1_TDE_RICA.mat) contains two arrays from the same fit for recording 20240508-185610. Motif numbers are one-based. Their order and signs are preserved.

| MATLAB variable | Dimensions | Interpretation |
| --- | --- | --- |
| `icaWorm2` | 8 × 99 × 7 | Delay in frames × centerline interval from nose to neck × motif (Supplementary Fig. 7a). The 99 intervals span 100 sampled centerline points. |
| `ampIca2Nan` | 1,999 × 7 | Time-matched brightfield frame × motif (Supplementary Fig. 7b). Column 5 gives the motif amplitude shown in Fig. 2d and Supplementary Fig. 7d. |

Run the following in MATLAB from this directory to inspect motif 5. The horizontal axis of the second plot is a frame index. Use the source data time column for measured times.

```matlab
S = load('Worm1_TDE_RICA.mat');
assert(isequal(size(S.icaWorm2), [8 99 7]));
assert(isequal(size(S.ampIca2Nan), [1999 7]));
k = 5;
figure;
subplot(2,1,1);
imagesc((1:99)/99, 1:8, S.icaWorm2(:,:,k));
set(gca,'YDir','reverse');
xlabel('Position along centerline'); ylabel('Delay (frames)'); colorbar;
subplot(2,1,2);
plot(1:1999, S.ampIca2Nan(:,k));
xlabel('Frame'); ylabel('Motif amplitude');
```

Keep NaNs in place to preserve frame alignment. This file does not contain behavioral labels, fluorescence traces, raw images, or the fitted MATLAB object. For the input and refitting procedure, see the [workflow](../README.md). A new fit may change signs and component order.
