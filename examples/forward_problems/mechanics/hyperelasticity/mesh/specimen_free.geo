// specimen.geo with a name for the rest of its boundary, i.e. the hole, notches
// and sides. Strong forms have to impose that these are free of traction
Include "specimen.geo";
free() = Boundary{ Physical Surface{1}; };
free() -= {bottom(), top()};
Physical Curve("free", 3) = {free()};
