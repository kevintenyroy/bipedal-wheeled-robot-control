"""
cad_mass_properties.py
----------------------
Extracts geometric mass properties of the bipedal wheeled robot from its
SolidWorks STEP export and turns them into the lumped parameters used by the
planar balancing model.

Pipeline
  1. Import every solid of the STEP assembly with gmsh (OpenCASCADE kernel).
  2. For every solid read volume V, centroid c and the unit-density inertia
     tensor J (about the centroid).
  3. Assign a mass to every solid:
       - off-the-shelf parts (wheels, actuators, PC, battery, ...) get their
         datasheet / estimated mass, spread uniformly over their CAD volume;
       - everything else gets a material density (printed PLA, steel, aluminium,
         rubber) based on its part name.
  4. Split the robot into two rigid bodies:
       wheels (rotate about the axle)  and  body (everything else, legs locked).
  5. Compute M, body COM, pitch inertia about the COM, wheel mass/inertia, wheel
     radius and the axle position. Write params.json and a parts table.

CAD frame (SolidWorks export): X = lateral (wheel axle direction),
Y = up, Z = forward/backward. Pitch is rotation about X.

Usage:
    python cad_mass_properties.py path/to/robot.STEP  [out_dir]
"""
import sys
import os
import json
import csv
import numpy as np

# ---------------------------------------------------------------------------
# Mass assumptions
# ---------------------------------------------------------------------------
# Off-the-shelf components: fixed mass in kg (per instance).
# key = ASCII fragment of the SolidWorks part name.
COTS_MASS = {
    "hooverboard":   3.60,   # 10" hoverboard hub-motor wheel incl. tyre (estimate)
    "RMDX8":         0.71,   # MyActuator RMD-X8 Pro V2 (RobotShop spec: 710 g)
    "BLDC Driver":   0.25,   # hoverboard FOC mainboard in housing (estimate)
    "Zotac":         1.00,   # Zotac ZBOX mini PC (estimate)
    "Aku 36V":       1.05,   # 36 V 4.4 Ah Li-ion pack, 10S2P 18650 (estimate)
    "PaceCatLidar":  0.19,   # 2D lidar (estimate)
    "Maxon":         0.20,   # Maxon DC motor (estimate)
    "DCS 303":       0.15,   # DC-DC converter (estimate)
    "LEVINA TENTE":  0.20,   # 75 mm rest castor (estimate)
}
# Material densities in kg/m^3
RHO = {
    "pla":    700.0,   # 3D printed PLA, effective (approx. 4 walls + 30 % infill)
    "steel":  7850.0,
    "alu":    2700.0,
    "rubber": 1200.0,
}
# Name fragment -> material (checked in order, first match wins)
MATERIAL_RULES = [
    ("MGN12", "steel"), ("HIWIN", "steel"), ("rubaIGUS", "steel"),
    ("ysko", "steel"),            # "lozysko" = bearing
    ("Sprezyna", "steel"),        # gas spring
    ("spr", "steel"),             # tensioner spring
    ("pas", "rubber"),            # timing belt
    ("T5 Z", "alu"), ("21T52F", "alu"), ("RibAxe", "alu"),
]
DEFAULT_MATERIAL = "pla"
# Unnamed solids are sub-bodies of bearings, rail carriages, the MG995 servo...
UNNAMED_MATERIAL = "steel"
SERVO_TAG_MASS = 0.055   # MG995 servo (unnamed solid on top of the robot)

WHEEL_KEY = "hooverboard"


def classify(name, V, centroid):
    """Return (category, mass in kg) of one solid."""
    short = name.split("/")[-1] if name else ""
    for key, m in COTS_MASS.items():
        if key.lower() in short.lower():
            return key, m
    if short == "":
        # unnamed: the 31 cm^3 solid at the top is the MG995 servo
        if V > 25e-6 and centroid[1] > 0.70:
            return "MG995 servo", SERVO_TAG_MASS
        if V > 100e-6:          # two large unnamed housings at the rear
            return "unnamed housing (PLA)", RHO["pla"] * V
        return "unnamed small part (steel)", RHO[UNNAMED_MATERIAL] * V
    for frag, mat in MATERIAL_RULES:
        if frag.lower() in short.lower():
            return mat, RHO[mat] * V
    return DEFAULT_MATERIAL, RHO[DEFAULT_MATERIAL] * V


def read_step(path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 1)   # tight bounding boxes
    gmsh.model.occ.importShapes(path)
    gmsh.model.occ.synchronize()
    parts = []
    for d, t in gmsh.model.getEntities(3):
        parts.append(dict(
            tag=t,
            name=gmsh.model.getEntityName(d, t),
            V=gmsh.model.occ.getMass(d, t),
            c=np.array(gmsh.model.occ.getCenterOfMass(d, t)),
            J=np.array(gmsh.model.occ.getMatrixOfInertia(d, t)).reshape(3, 3),
            bb=np.array(gmsh.model.occ.getBoundingBox(d, t)),
        ))
    gmsh.finalize()
    return parts


def lump(parts):
    """Combine parts into body and wheel lumped parameters."""
    rows = []
    body = dict(m=0.0, mc=np.zeros(3), list=[])
    wheels = []
    for p in parts:
        cat, m = classify(p["name"], p["V"], p["c"])
        J = p["J"] * (m / p["V"])          # scale unit-density tensor to mass
        q = dict(name=p["name"].split("/")[-1] or "(unnamed)", cat=cat, m=m,
                 c=p["c"], J=J, V=p["V"], bb=p["bb"])
        rows.append(q)
        if cat == WHEEL_KEY:
            wheels.append(q)
        else:
            body["list"].append(q)
            body["m"] += m
            body["mc"] += m * p["c"]
    M = body["m"]
    c_b = body["mc"] / M
    # body inertia tensor about its COM (parallel axis theorem)
    I_b = np.zeros((3, 3))
    for q in body["list"]:
        d = q["c"] - c_b
        I_b += q["J"] + q["m"] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    # wheels
    assert len(wheels) == 2, "expected two drive wheels"
    m_w1 = wheels[0]["m"]
    axle = np.mean([w["c"] for w in wheels], axis=0)
    Iw_axis = sum(w["J"][0, 0] for w in wheels)   # about X (axle) axis
    return rows, dict(M=M, c_b=c_b, I_b=I_b, wheels=wheels, axle=axle,
                      m_w=2 * m_w1, I_w=Iw_axis)


def wheel_radius(wheels):
    """Wheel radius from the wheel bounding box (Y-Z extent)."""
    rs = []
    for w in wheels:
        bb = w["bb"]
        rs.append(0.5 * min(bb[4] - bb[1], bb[5] - bb[2]))
    return float(min(rs))


def main():
    step = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out, exist_ok=True)
    parts = read_step(step)
    rows, L = lump(parts)
    r = wheel_radius(L["wheels"])

    # Geometry in the pitch plane (Y up, Z forward)
    axle = L["axle"]
    d = L["c_b"] - axle
    l = float(np.hypot(d[1], d[2]))                # axle -> body COM distance
    trim = float(np.degrees(np.arctan2(d[2], d[1])))  # COM lean in CAD pose
    I_bx = float(L["I_b"][0, 0])                   # pitch inertia about COM

    params = dict(
        M_body=float(L["M"]), m_wheels=float(L["m_w"]), m_total=float(L["M"] + L["m_w"]),
        l_com=l, r_wheel=r, I_body_pitch_com=I_bx, I_wheels_axle=float(L["I_w"]),
        axle_cad_m=list(map(float, axle)), com_body_cad_m=list(map(float, L["c_b"])),
        com_offset_cad_deg=trim, n_solids=len(parts),
        assumptions=dict(COTS_MASS=COTS_MASS, RHO=RHO),
    )
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(params, f, indent=2)

    # Parts table grouped by name
    groups = {}
    for q in rows:
        k = (q["name"], q["cat"])
        g = groups.setdefault(k, dict(n=0, m=0.0, V=0.0))
        g["n"] += 1
        g["m"] += q["m"]
        g["V"] += q["V"]
    with open(os.path.join(out, "mass_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "category", "count", "volume_cm3", "mass_kg"])
        for (n, c), g in sorted(groups.items(), key=lambda kv: -kv[1]["m"]):
            w.writerow([n, c, g["n"], round(g["V"] * 1e6, 1), round(g["m"], 4)])

    print(json.dumps({k: v for k, v in params.items() if k != "assumptions"}, indent=2))


if __name__ == "__main__":
    main()
