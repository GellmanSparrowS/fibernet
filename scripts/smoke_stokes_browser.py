"""Exercise installed native pressure solve, VTU writer and local browser."""

import argparse
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

from fibernet.viz.stokes_browser import _scenes
from fibernet.examples.tet4_periodic_pore import _voxel_bundle
from fibernet.sim.tet4_open_stokes import solve_open_pressure_stokes, write_open_stokes_velocity_vtu


def _check_browser(url, args, expected, coverage, pressure_slice=None):
    with sync_playwright() as p:
        b = p.chromium.launch(
            executable_path=args.browser_executable,
            channel=args.browser_channel,
            chromium_sandbox=True,
            args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"],
        )
        try:
            page=b.new_page(viewport={"width":1200,"height":740}, device_scale_factor=1)
            errors=[]
            page.on("pageerror", lambda exc:errors.append(str(exc)))
            page.goto(url,wait_until="load")
            page.wait_for_function("document.querySelector('canvas') !== null")
            page.locator("#set-view").click()
            page.wait_for_timeout(700)
            assert expected in page.locator("#details").text_content()
            if coverage is not None:
                seen = page.locator("#cap-coverage").inner_text().strip()
                assert seen == coverage, (seen, coverage)
            def image():
                return Image.open(BytesIO(page.screenshot())).convert("RGB").crop((80,180,880,640))
            a=image()
            colored=sum((max(px)-min(px)>30 and min(px)<120) for px in a.get_flattened_data())
            assert colored>1000
            page.locator("#wall-toggle").click()
            page.wait_for_timeout(500)
            assert page.locator("#wall-toggle").get_attribute("aria-pressed")=="true"
            delta=sum(max(px)>10 for px in ImageChops.difference(a,image()).get_flattened_data())
            assert not errors and delta>2000,(errors,delta)
            if pressure_slice is not None:
                page.locator("#wall-toggle").click()
                page.wait_for_timeout(400)
                trace_image = image()
                assert page.locator("#speed-legend").is_visible()
                assert not page.locator("#pressure-legend").is_visible()
                toggle = page.locator("#pressure-toggle")
                toggle.click()
                assert toggle.get_attribute("aria-pressed") == "true"
                assert "Pa" in page.locator("#pressure-legend").inner_text()
                assert not page.locator("#speed-legend").is_visible()
                # This fixture has positive pressure at the cut. A blank canvas
                # or the current Viridis traces cannot satisfy both pixel checks.
                def pressure_rendered(frame):
                    warm = sum(r > b + 25 and r > g + 15
                               for r, g, b in frame.get_flattened_data())
                    changed = sum(max(px) > 10 for px in
                        ImageChops.difference(trace_image, frame).get_flattened_data())
                    return warm > 300 and changed > 1000

                def wait_for_frame(predicate):
                    for _ in range(25):
                        if predicate(image()):
                            return
                        page.wait_for_timeout(200)
                    raise AssertionError("Expected field did not render")

                wait_for_frame(pressure_rendered)
                toggle.click()
                assert page.locator("#speed-legend").is_visible()
                assert not page.locator("#pressure-legend").is_visible()
                wait_for_frame(lambda frame: sum(max(px) > 10 for px in
                    ImageChops.difference(trace_image, frame).get_flattened_data()) < 75)
                assert not errors, errors
            else:
                assert page.locator("#pressure-toggle").count() == 0
            page.set_viewport_size({"width":390,"height":730})
            bb=page.locator("#details").bounding_box()
            assert bb["x"]>=0 and bb["x"]+bb["width"]<=390
            return delta,colored
        finally:
            b.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    p=parser.add_mutually_exclusive_group()
    p.add_argument("--browser-executable")
    p.add_argument("--browser-channel")
    args=parser.parse_args()
    with TemporaryDirectory() as directory:
        run=Path(directory)
        files=[]
        for name,flags,sign in (("forward",[],1),("reverse",["--reverse"],-1)):
            target=run/name
            subprocess.run([sys.executable,"-I","-m","fibernet.examples.tet4_stokes_browser_demo",
                            "--output",str(target),*flags],cwd=run,check=True,timeout=45,capture_output=True)
            physical=json.loads((target/"summary.json").read_text(encoding="utf-8"))
            assert physical["tetrahedra"]==2268 and physical["axial_flow_m3_s"]*sign>0
            assert physical["cap_mass_relative_error"]<1e-8
            files.append(target/"velocity.vtu")
        pos,rev=files
        _,_,meta,_=_scenes(rev,True)
        assert meta["traces"]==49 and meta["cells"]==2268
        bad=run/"unsupported.vtu"; bad.write_text("<VTKFile type='ImageData'/>",encoding="utf-8")
        try: _scenes(bad)
        except ValueError as err: assert "Expected FiberNet's" in str(err)
        else: raise AssertionError("Unsupported VTK input was admitted")
        nonsource=run/"not-a-file.vtu"
        nonsource.mkdir()
        try: _scenes(nonsource)
        except ValueError as err: assert "regular" in str(err)
        else: raise AssertionError("Admitted a nonregular VTU input")
        narrow = _narrow_fixture(run)
        _, _, previous, _ = _scenes(narrow)
        _, skin, components, _ = _scenes(narrow, cap_components=True)
        assert previous["traces"] == 9 and components["cap_traces"] == [45, 4]
        assert not skin.GetCellData().HasArray("fibernet_surface_owner")
        delta, colored = _replay(run, pos, args, "49 streamlines · 2,268 tetra10 cells")
        _, _, cut_scene, _ = _scenes(narrow, cap_components=True, pressure_slice=.47)
        assert cut_scene["pressure_section"].GetNumberOfPolys() > 20
        cut_min, cut_max = cut_scene["pressure_range_Pa"]
        assert cut_max > max(cut_min, 0.)
        narrow_delta, _ = _replay(run, narrow, args, "49 streamlines · 1,128 tetra10 cells",
                                 "2 / 2 cap components traced", pressure_slice=.47)
        print(json.dumps(dict(cells=2268, render_changed_pixels=delta,
            colored_pixels=colored, saved_file_replay=True, reverse_cap=True,
            offset_cap_traces=components["cap_traces"], offset_render_changed_pixels=narrow_delta)))


def _narrow_fixture(run):
    left = set(product(range(10), range(4), range(4)))
    narrow = set(product(range(10), [8], [8]))
    cross = set(product([4, 5], range(4, 9), [3])) | set(product([4, 5], [8], range(3, 9)))
    grid = _voxel_bundle(left | narrow | cross)
    result = solve_open_pressure_stokes(grid, pressure_drop_Pa=.0035,
        viscosity_Pa_s=.001, solver="direct", include_quadratic_velocity=True)
    assert len(grid.tetrahedra) == 1128 and result.axial_flow_m3_s > 0
    assert result.cap_mass_relative_error < 1e-8
    target = run / "offset-opening.vtu"
    write_open_stokes_velocity_vtu(target, result.quadratic_velocity, include_pressure=True)
    return target


def _replay(run, path, args, expected, coverage=None, *, pressure_slice=None):
    flags = ["--cap-components"] if coverage else []
    if pressure_slice is not None:
        flags += ["--pressure-slice", str(pressure_slice)]
    with socket.socket() as s:
        s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    with (run/"server.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,"-I","-m","fibernet.viz.stokes_browser",str(path),"--port",str(port),*flags],
                              stdout=log,stderr=subprocess.STDOUT,cwd=run)
        try:
            for _ in range(100):
                try:
                    with urlopen(url,timeout=.4) as response: assert response.status==200
                    break
                except OSError:
                    assert proc.poll() is None,(run/"server.log").read_text(encoding="utf-8")
                    time.sleep(.2)
            else: raise RuntimeError("Local Stokes browser did not start")
            return _check_browser(url,args,expected,coverage,pressure_slice)
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__=="__main__":
    main()
