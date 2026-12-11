// jelly_finger.scad
// Parametric parts for the jelly fingertip on a Waveshare RoArm-M3-S.
// For a print service, run:  python export_stl.py   It exports every STL file from this file and checks each one.
// By hand: open in OpenSCAD (free, openscad.org), set PART, press F6 to render, then File > Export > STL.
// Print by FDM, 0.2 mm layers, 100% infill, no supports. PETG for mould and plug, PLA or PETG for the rest.
// Each part comes out in its print orientation.
//
//   Fingertips:        "carrier" x10   "plug" x2, plus one with mem_t = 2.0 and one with mem_t = 3.0   "mould" x2
//   Hand-press bench:  "cradle" x1     "template" x1   "stylus" x3   "probe" x1
//   On the arm:        "saddle" x1     "anvil" x1 with grasp_w = 5 and x1 with grasp_w = 20   "dummy" x1

PART = "all";   // one of the names above, or "all" to see every part side by side

// ---------- fingertip sizes in mm ----------
pad_l   = 44;    // gel footprint, along the jaw
pad_w   = 28;    // gel footprint, across the jaw
win_l   = 28;    // membrane window (the air pocket sits behind it)
win_w   = 14;
bolt_x  = 18;    // electrode bolts: half spacing along the jaw
bolt_y  = 10.5;  // electrode bolts: half spacing across the jaw
plate_l = 62;    // carrier plate
plate_w = 34;
plate_t = 3;
rail_h  = 3;     // height of the feet on the back, they clear the bolt heads and wires
rim_h   = 4.5;   // gel thickness over the plate around the edge
mem_t   = 2.5;   // membrane thickness over the air pocket
mesa_h  = 1.5;   // how far the membrane stands proud of the rim
bolt_d  = 1.9;   // M2 bolts cut their own thread in this hole, which seals it
washer_d = 5;    // outer diameter of the M2 washers on the back of the plate
clr     = 0.25;  // sliding clearance between printed parts

// ---------- hand-press bench ----------
tip_d   = 5;     // ball tip of the stylus and of the probe
tpl_t   = 6;     // thickness of the template plate that guides the stylus
tpl_gap = 1.5;   // air gap between the template and the top of the skin

// ---------- RoArm-M3-S gripper ----------
// I read these from the meshes in Waveshare's ROS package (github.com/waveshareteam/roarm_ws), not from a real arm.
// When the arm arrives I measure the five numbers marked CHECK with calipers, and reprint saddle and anvil if they differ.
fix_pair   = 25.1;  // CHECK fixed jaw: centre to centre of the two M3 holes that sit side by side
fix_tip_dx = 13.1;  // CHECK fixed jaw: from that pair to the single M3 hole near the tip
fix_pair_r = 51.1;  // CHECK fixed jaw: from the gripper servo axis to that pair, along the jaw
mov_pair   = 25.1;  // CHECK moving jaw: centre to centre of its two M3 holes that sit side by side
mov_tip_dx = 32.5;  // CHECK moving jaw: from that pair to the single M3 hole near the tip
mov_pair_r = 30.9;  // moving jaw: from the servo axis to that pair
fix_off    = 10.0;  // fixed jaw gripping face to the servo axis
mov_off    = 6.0;   // moving jaw gripping face to the servo axis
pad_r      = 52;    // where the centre of the pad sits, from the servo axis along the jaw
sad_t      = 5;     // saddle thickness
grasp_w    = 20;    // anvil: object thickness at which its face is parallel to the pad
anv_base   = 2;     // anvil: thickness of the thin tongue that carries the locating pegs
$fn = 48;

core_h = rim_h + mesa_h - mem_t;   // height of the plug core above the plate (3.5 with defaults)

// Electrode order E0..E7, counterclockwise seen from the gel side (x along the jaw, y across, as below), so
// clockwise seen from the back as the carrier sits gel down on the arm. The firmware and Python use the same order.
function bolts() = [[-bolt_x,-bolt_y],[0,-bolt_y],[bolt_x,-bolt_y],[bolt_x,0],
                    [bolt_x,bolt_y],[0,bolt_y],[-bolt_x,bolt_y],[-bolt_x,0]];
// small blind pits that key the gel onto the plate
function pits() = [[-bolt_x/2,-bolt_y],[bolt_x/2,-bolt_y],[-bolt_x/2,bolt_y],[bolt_x/2,bolt_y],
                   [-bolt_x,-bolt_y/2],[-bolt_x,bolt_y/2],[bolt_x,-bolt_y/2],[bolt_x,bolt_y/2]];

module rrect(l, w, r) { offset(r = r) square([l - 2*r, w - 2*r], center = true); }
module rbox(l, w, h, r = 2) { linear_extrude(h) rrect(l, w, r); }
// solid that blends one rounded rectangle (bottom) into another (top)
module frustum(l1, w1, l2, w2, h, r = 2) {
  hull() {
    linear_extrude(0.01) rrect(l1, w1, r);
    translate([0, 0, h - 0.01]) linear_extrude(0.01) rrect(l2, w2, r);
  }
}

// ---------- 1. carrier plate. Gel face is the top (z = plate_t). Print it gel face DOWN. ----------
module carrier() {
  difference() {
    union() {
      rbox(plate_l, plate_w, plate_t, 3);
      for (sx = [-1, 1])                       // two feet under the end tabs, the cable ties clamp here
        translate([sx * (plate_l/2 - 4), 0, -rail_h]) rbox(8, plate_w, rail_h + 0.01, 1.5);
    }
    translate([0, 0, -1]) rbox(win_l, win_w, plate_t + 2, 2);                         // window
    for (p = bolts()) translate([p[0], p[1], -1]) cylinder(d = bolt_d, h = plate_t + 2);   // bolt holes
    for (p = pits())  translate([p[0], p[1], plate_t - 1.5]) cylinder(d = 2.5, h = 2);     // key pits
    // notches for two cable ties, one on each end tab
    for (sx = [-1, 1], sy = [-1, 1])
      translate([sx * (plate_l/2 - 4.5), sy * (plate_w/2), 0])
        cube([3.6, 3, 2 * (plate_t + rail_h) + 2], center = true);
  }
}

// ---------- 2. casting plug. Goes through the window from the back and forms the air pocket. ----------
module plug() {
  flange_t = 2;
  fl_l = min(win_l + 3, 2*bolt_x - washer_d - 1);                                     // the flange stays 0.5 mm clear of the washers
  fl_w = min(win_w + 2, 2*bolt_y - washer_d - 1);
  translate([0, 0, -flange_t]) rbox(fl_l, fl_w, flange_t, 2);                         // stop flange
  rbox(win_l - 2*clr, win_w - 2*clr, plate_t + 0.01, 2);                              // neck in the window
  translate([0, 0, plate_t])
    frustum(win_l - 2*clr, win_w - 2*clr, win_l - 4, win_w - 4, core_h, 2);          // tapered core
  translate([0, 0, -flange_t - 8]) rbox(10, 4, 8.01, 1);                              // pull tab
}

// ---------- 3. tray mould. The carrier sits on top, gel face down. ----------
module mould() {
  wall = 4; floor_t = 3; lip = 2;
  bl = plate_l + 2*wall + 1;
  bw = plate_w + 2*wall + 1;
  depth = rim_h + mesa_h;
  difference() {
    translate([0, 0, -(depth + floor_t)]) rbox(bl, bw, depth + floor_t + lip, 3);
    rbox(plate_l + 0.6, plate_w + 0.6, lip + 1, 3);                                   // seat for the plate
    translate([0, 0, -rim_h]) rbox(pad_l, pad_w, rim_h + 0.1, 3);                     // rim cavity
    translate([0, 0, -depth])
      frustum(win_l - 2, win_w - 2, win_l + 2, win_w + 2, mesa_h + 0.05, 2);          // membrane mesa
    // overflow channels under the plate, one on each long side
    for (sy = [-1, 1])
      translate([0, sy * (pad_w/2 + bw/4), -0.75]) cube([3, bw/2, 1.5], center = true);
  }
}

// ---------- 4. probe post. Its base drops into the pocket in the middle of the cradle. ----------
module probe() {
  rbox(12, 12, 2, 2);
  cylinder(d = 8, h = 12);
  translate([0, 0, 12]) cylinder(d1 = 8, d2 = tip_d, h = 4);
  translate([0, 0, 16]) sphere(d = tip_d);
}

// ---------- 5. cradle. Glue it ACROSS the free end of the load cell. Holds a cartridge, or the probe. ----------
module cradle() {       // z = 0 is the face the two cartridge feet stand on
  t = 4;
  difference() {
    union() {
      translate([0, 0, -t]) rbox(plate_l + 4, 16, t, 2);                                  // beam, the only part that touches the load cell
      for (sx = [-1, 1]) {
        translate([sx * (plate_l/2 - 3), 0, -t]) rbox(10, plate_w + 4, t, 2);             // pads under the feet
        translate([sx * (plate_l/2 + 1.15), 0, 0]) rbox(1.7, plate_w + 4, 2, 0.5);        // end stops
        for (sy = [-1, 1])
          translate([sx * (plate_l/2 - 3), sy * (plate_w/2 + 1.15), 0]) rbox(10, 1.7, 2, 0.5);   // side stops
      }
    }
    translate([0, 0, -1.5]) rbox(12.5, 12.5, 2, 2);                                       // the probe base drops in here
  }
}

// ---------- 6. template. Sits on the cartridge and guides the stylus to 6 of the 12 press points. ----------
// Turn it end for end to reach the other 6. The notch marks the arrow end.
function press_points() = [for (i = [0:3], j = [0:2]) if ((i + j) % 2 == 0)
                           [-win_l/2 + (i + 0.5) * win_l/4, -win_w/2 + (0.2 + 0.3 * j) * win_w]];
module template() {     // z = 0 is the gel face of the carrier plate
  top = rim_h + mesa_h + tpl_gap;
  ol = plate_l + 4; ow = plate_w + 4;
  difference() {
    union() {
      translate([0, 0, top]) rbox(ol, ow, tpl_t, 3);                                      // guide plate
      for (sx = [-1, 1]) translate([sx * (ol/2 - 4.75), 0, -2]) rbox(9.5, ow, top + 2.01, 1);   // end blocks, stand on the end tabs
    }
    translate([0, 0, -3]) rbox(plate_l + 0.6, plate_w + 0.6, 3, 3);                       // pocket that grips the carrier plate
    for (h = press_points()) translate([h[0], h[1], top - 1]) cylinder(d = tip_d + 0.5, h = tpl_t + 2);
    translate([-ol/2, 0, top - 1]) cylinder(d = 7, h = tpl_t + 2, $fn = 3);               // arrow notch
  }
}

// ---------- 7. stylus. Press through the template holes with this. Same ball tip as the probe. ----------
module stylus() {
  cylinder(d = 14, h = 10);
  translate([0, 0, 10]) cylinder(d1 = 14, d2 = tip_d, h = 4);
  translate([0, 0, 14]) cylinder(d = tip_d, h = 22);
  translate([0, 0, 36]) sphere(d = tip_d);
}

// ---------- 8. saddle. Bolts onto the FIXED jaw of the RoArm-M3-S. The cartridge sits on it. ----------
module slot(d, l, h)     { hull() for (s = [-1, 1]) translate([s * l/2, 0, 0]) cylinder(d = d, h = h); }
module hexslot(af, l, h) { hull() for (s = [-1, 1]) translate([s * l/2, 0, 0]) cylinder(d = af / cos(30), h = h, $fn = 6); }
module saddle() {       // z = 0 sits on the jaw, +x points to the jaw tip, x = 0 is under the pad centre
  xs = fix_pair_r - pad_r;
  difference() {
    union() {
      rbox(plate_l + 4, plate_w, sad_t, 2);
      for (sx = [-1, 1])                                         // ridges that stop the cartridge sliding along the jaw
        translate([sx * (plate_l/2 + 1.15), 0, sad_t]) rbox(1.7, plate_w, 1.2, 0.5);
    }
    for (p = [[xs, fix_pair/2], [xs, -fix_pair/2], [xs + fix_tip_dx, 0]])
      translate([p[0], p[1], 0]) {
        translate([0, 0, -1]) slot(3.6, 2, sad_t + 2);           // M3 x 6 screw comes up from behind the jaw
        translate([0, 0, sad_t - 2.6]) hexslot(5.9, 2, 3);       // M3 nut drops in from the top
      }
    for (sx = [-1, 1])                                           // grooves on the jaw side for the two cable ties
      translate([sx * (plate_l/2 - 4.5), 0, 0]) cube([3.6, plate_w + 2, 3.2], center = true);
  }
}

// ---------- 9. anvil. Sits on the MOVING jaw. Its face is parallel to the pad when the gap is grasp_w. ----------
anv_A  = pad_r - win_l/2 - 2;                                                  // servo axis to the start of the face, along the fixed jaw
anv_X  = sad_t + rail_h + plate_t + rim_h + mesa_h - fix_off + grasp_w;        // face height over the servo axis when gripping
anv_a  = asin((mov_off + anv_base) / sqrt(anv_A*anv_A + anv_X*anv_X)) + atan2(anv_X, anv_A);   // jaw opening in degrees
anv_r1 = anv_A * cos(anv_a) + anv_X * sin(anv_a);                              // wedge start, along the moving jaw
anv_r2 = max((anv_A + win_l + 4) * cos(anv_a) + anv_X * sin(anv_a), mov_pair_r + mov_tip_dx + 3.5);
anv_n2 = anv_base + (anv_r2 - anv_r1) * tan(anv_a);                            // wedge height at its far end
echo(str("anvil for ", grasp_w, " mm objects: jaw open ", anv_a, " degrees, gripper command about ", 3.14 - anv_a * PI / 180, " rad"));
module anvil() {        // x runs along the moving jaw from the servo axis, y is height above its gripping face
  anv_w = 30; r0 = mov_pair_r - 4;
  difference() {
    union() {
      linear_extrude(anv_w, center = true)
        polygon([[r0, 0], [anv_r2, 0], [anv_r2, anv_n2], [anv_r1, anv_base], [r0, anv_base]]);
      for (s = [-1, 1])                                          // two pegs drop into the pair of M3 holes
        translate([mov_pair_r, 0, s * mov_pair/2]) rotate([90, 0, 0]) cylinder(d = 3.0, h = 1.3);
    }
    // pilot for one M3 x 10 screw, driven from the outside of the jaw through its tip hole
    translate([mov_pair_r + mov_tip_dx, -1, 0]) rotate([-90, 0, 0]) cylinder(d = 2.6, h = 10);
  }
}

// ---------- 10. dummy pad. Glue it onto a spare carrier: a rigid stand-in for the gel with the same outline. ----------
module dummy() {
  rbox(pad_l, pad_w, rim_h, 3);
  translate([0, 0, rim_h]) frustum(win_l + 2, win_w + 2, win_l - 2, win_w - 2, mesa_h, 2);
}

if (PART == "carrier")  rotate([180, 0, 0]) translate([0, 0, -plate_t]) carrier();           // gel face on the bed
if (PART == "plug")     rotate([180, 0, 0]) translate([0, 0, -(plate_t + core_h)]) plug();    // core tip on the bed
if (PART == "mould")    translate([0, 0, rim_h + mesa_h + 3]) mould();
if (PART == "probe")    probe();
if (PART == "cradle")   translate([0, 0, 4]) cradle();
if (PART == "template") rotate([180, 0, 0]) translate([0, 0, -(rim_h + mesa_h + tpl_gap + tpl_t)]) template();   // guide plate on the bed
if (PART == "stylus")   stylus();
if (PART == "saddle")   saddle();                                                             // jaw face on the bed
if (PART == "anvil")    translate([0, 0, 15]) anvil();                                        // lying on its side
if (PART == "dummy")    dummy();
if (PART == "all") {
  translate([0, 0, plate_t]) rotate([180, 0, 0]) carrier();
  translate([0, 45, plate_t + core_h]) rotate([180, 0, 0]) plug();
  translate([0, -55, rim_h + mesa_h + 3]) mould();
  translate([50, 45, 0]) probe();
  translate([80, 0, 4]) cradle();
  translate([80, -55, rim_h + mesa_h + tpl_gap + tpl_t]) rotate([180, 0, 0]) template();
  translate([70, 45, 0]) stylus();
  translate([160, 0, 0]) saddle();
  translate([100, -110, 15]) anvil();
  translate([160, -55, 0]) dummy();
}
