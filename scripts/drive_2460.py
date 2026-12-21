"""Drive the local 2460 policy over a rise followed by a drop."""
import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import xml.etree.ElementTree as ET

import drive_com12 as drive
from wheelleg.backends.mujoco import warp_physics


def main(*, h2955=False):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--up-mm', type=int, choices=range(0,41), default=5)
    p.add_argument('--down-mm', type=int, choices=range(15,51), default=20)
    p.add_argument('--reverse', action='store_true', help='Put course behind robot')
    p.add_argument('--edge-angle', type=float, default=0., help='Signed ledge angle in degrees, up to 35')
    args, rest = p.parse_known_args()
    if not -35 <= args.edge_angle <= 35:
        p.error('--edge-angle must be in [-35,35]')
    if args.down_mm < args.up_mm:
        p.error('The landing floor must be at or below the start. Set --down-mm at least as high as --up-mm.')
    angle=math.radians(args.edge_angle)
    if h2955:
        sys.argv = [sys.argv[0], *rest]
    else:
        checkpoint = drive.ROOT / 'exports/wheelleg_v3/policy.pt'
        sys.argv = [sys.argv[0], '--checkpoint', str(checkpoint), '--fps', '120',
                '--preview','native','--stall-guard','--speed', '0.45', '--coupled-yaw','--turn-speed', '1.8', *rest]
    build = warp_physics.build
    sign = -1 if args.reverse else 1
    rise = args.up_mm / 1000
    landing = rise - args.down_mm / 1000
    with TemporaryDirectory(prefix='wheelleg_course_') as tmp:
        def course(*pos, **kwargs):
            xml = build(*pos, **kwargs)
            tree = ET.parse(xml)
            world = tree.getroot().find('worldbody')
            for geom in world.findall('geom'):
                if geom.get('name','').startswith('vis_'):
                    world.remove(geom)
            world.find("geom[@name='floor']").set('pos', f'0 0 {landing}')
            def platform(name, start, end, top, color):
                ET.SubElement(world,'geom',name=name,type='box',
                    pos=f'{sign*(start+end)*math.cos(angle)/2} {sign*(start+end)*math.sin(angle)/2} {top-.06}',
                    quat=f'{math.cos(angle/2)} 0 0 {math.sin(angle/2)}',
                    size=f'{(end-start)/2} 1 .06',rgba=color,
                    contype='2',conaffinity='1',friction='1 0.005 0.0001')
            if rise:
                platform('approach',-2.,.22,0.,'.32 .42 .52 1')
                platform('ledge',.22,1.02,rise,'.88 .52 .15 1')
            else:
                platform('ledge',-2.,.22,0.,'.88 .52 .15 1')
            path = Path(tmp)/'drive.xml'
            tree.write(path)
            return path
        print(f'{"H2955" if h2955 else "2460"} | {"S" if args.reverse else "W"} | up {args.up_mm} mm | down {args.down_mm} mm | edge {args.edge_angle:g} deg')
        with patch.object(warp_physics,'build',course):
            # Only the preview knows this wall's pose. No map input to the actor.
            wall = (sign*math.cos(angle),sign*math.sin(angle),.22) if args.up_mm>=30 else None
            drive.main(known_wall=wall, enable_locks=h2955)


if __name__ == '__main__':
    main()
