# Reference verification ? 2026-11-28

All five originally cited publications and both data providers were checked against original institutional or publisher records. One additional verified reference (Viola and Jones) documents the detector background. The references below are the canonical bibliography for this project.

## What the sources support
- [1] Sections 2?4 distinguish integral, variance and hybrid projections. Our dark-weighted row/column sums are only a related baseline; they do not reproduce the published eye-boundary detector or HPF.
- [2] Section 3, Eq. (4), and Table 1 (PDF page 5): worse-eye normalized error; published success at thresholds 0.05, 0.10, 0.25 is 82.5%, 93.4%, 98.0%, respectively. The same table reports 94.8% at 0.25 for Zhou and Geng, with the stricter thresholds missing. Treat that number as a secondary citation, not a measurement performed here. Different ROIs and evaluation denominators prevent direct superiority claims. Full paper: https://www.inb.uni-luebeck.de/fileadmin/files/PUBPDFS/TiBa11b.pdf
- [3] Microsoft Research's ICCV 2003 record describes two-camera stereo novel-view synthesis. It is qualitative context, not a numerical comparator.
- [4] ETH Zurich's record describes a single Kinect hybrid depth/color sensor and 3D face rendering/compositing. Not a head-to-head comparison with our RGB-only method.
- [5] Columbia's official dataset page confirms 5,880 photographs of 56 participants, five head poses and vertical targets 0 and +/-10 degrees; the paper concerns detection of gaze locking rather than image correction. The project uses a subset, and corrected-eye angular truth is unavailable.
- [6] BioID confirms 1,521 grayscale images of 23 people, with manual eye positions; the development/test image split is not necessarily subject-disjoint.
- [7] Publisher record confirms the boosted cascade face detection paper. We use existing OpenCV models, not a newly trained detector or an exact reimplementation of that paper.

All experiment timings, accuracy figures and improvement ratios attributed to this project come from project-generated result files; they are not literature results. No published claim of state-of-the-art performance is made.

## Canonical references

[1] Z.-H. Zhou and X. Geng, "Projection functions for eye detection," Pattern Recognition, vol. 37, no. 5, pp. 1049-1056, 2004. DOI: https://doi.org/10.1016/j.patcog.2003.09.006 ; publisher: https://www.sciencedirect.com/science/article/abs/pii/S0031320303003674 ; author manuscript: https://www.lamda.nju.edu.cn/publication/pr04.pdf

[2] F. Timm and E. Barth, "Accurate Eye Centre Localisation by Means of Gradients," Proc. VISAPP, pp. 125-130, 2011. DOI: https://doi.org/10.5220/0003326101250130 ; original PDF: https://www.inb.uni-luebeck.de/fileadmin/files/PUBPDFS/TiBa11b.pdf (Eq. 4 and Table 1).

[3] A. Criminisi, J. Shotton, A. Blake, and P. H. S. Torr, "Gaze Manipulation for One-to-one Teleconferencing," Proc. IEEE ICCV, pp. 191-198, 2003. DOI: https://doi.org/10.1109/ICCV.2003.1238340 ; authors institution: https://www.microsoft.com/en-us/research/publication/gaze-manipulation-for-one-to-one-teleconferencing/

[4] C. Kuster, T. Popa, J.-C. Bazin, C. Gotsman, and M. Gross, "Gaze Correction for Home Video Conferencing," ACM Transactions on Graphics, vol. 31, no. 6, Art. 174, pp. 174:1-174:6, 2012. DOI: https://doi.org/10.1145/2366145.2366193 ; ETH Zurich: https://cgl.ethz.ch/publications/papers/paperKus12.php

[5] B. A. Smith, Q. Yin, S. K. Feiner, and S. K. Nayar, "Gaze Locking: Passive Eye Contact Detection for Human-Object Interaction," Proc. ACM UIST, pp. 271-280, 2013. DOI: https://doi.org/10.1145/2501988.2501994 ; official dataset: https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/ (non-commercial research use).

[6] BioID, "BioID Face Database," official dataset description and manual eye-position annotations: https://www.bioid.com/face-database/ ; research archive: https://ftp.fau.de/pub/facedb/ . Follow the dataset terms.

[7] P. Viola and M. J. Jones, "Robust Real-Time Face Detection," International Journal of Computer Vision, vol. 57, no. 2, pp. 137-154, 2004. DOI: https://doi.org/10.1023/B:VISI.0000013087.49260.fb . Background for the boosted cascade; our implementation uses pretrained OpenCV cascades.
