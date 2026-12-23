// Gauge region of a flat tensile specimen with a central hole and two
// symmetric lateral notches above it, after Fig. 1 of Vinel et al. (2024).
// Units are mm. Linear triangles, refined around the hole and notches.
SetFactory("OpenCASCADE");
DefineConstant[
  width        = 12.0,  // specimen width
  height       = 24.0,  // height of the imaged region between the grips
  hole_radius  = 2.0,   // central hole
  notch_radius = 1.5,   // lateral semicircular notches
  notch_y      = 3.0,   // height of the notch centres above the hole centre
  lc_coarse    = 0.9,
  lc_fine      = 0.3
];

Rectangle(1) = {-width / 2, -height / 2, 0, width, height};
Disk(2) = {0, 0, 0, hole_radius};
Disk(3) = {-width / 2, notch_y, 0, notch_radius};
Disk(4) = { width / 2, notch_y, 0, notch_radius};
BooleanDifference(10) = { Surface{1}; Delete; }{ Surface{2, 3, 4}; Delete; };

eps = 1e-6;
bottom() = Curve In BoundingBox{-width / 2 - eps, -height / 2 - eps, -eps, width / 2 + eps, -height / 2 + eps, eps};
top()    = Curve In BoundingBox{-width / 2 - eps,  height / 2 - eps, -eps, width / 2 + eps,  height / 2 + eps, eps};

// finer elements in the band between the hole and the notches
Field[1] = Box;
Field[1].VIn  = lc_fine;
Field[1].VOut = lc_coarse;
Field[1].XMin = -width / 2;
Field[1].XMax =  width / 2;
Field[1].YMin = -hole_radius - 2.5;
Field[1].YMax =  notch_y + notch_radius + 1.0;
Field[1].Thickness = 3.0;
Background Field = 1;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;

Physical Surface("block_1", 1) = {10};
Physical Curve("bottom", 1) = {bottom()};
Physical Curve("top", 2) = {top()};

Mesh.ElementOrder = 1;
