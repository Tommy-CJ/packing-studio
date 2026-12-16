from math import ceil
from time import monotonic

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer
from scipy.spatial import cKDTree

from .models import load_clean_cloud


CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
QUADS = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                  [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
CARTON_COLORS = ((206, 159, 98), (106, 177, 209), (140, 192, 156),
                 (198, 142, 168), (204, 191, 112), (150, 150, 210))


class Viewport(QtInteractor):
    def __init__(self, parent):
        super().__init__(parent, auto_update=False, line_smoothing=True, multi_samples=4)
        self.set_background('#eef4fb', top='#dbe8f8')
        self.enable_parallel_projection()
        self.live = None
        self.live_actor = None
        self.live_source = None
        self.scan_mesh = None
        self.scan_floor = None
        self.packed_clouds = []
        self.point_size = 4
        self.point_density = 100
        self.round_points = True
        self.model_mode = 'observed'
        self.loading_actors = []
        self.mesh_sources = {}
        self.loading_timer = QTimer(self)
        self.loading_timer.setInterval(20)
        self.loading_timer.timeout.connect(self.advance_loading)

    def reset_scene(self):
        self.loading_timer.stop()
        self.loading_actors.clear()
        self.mesh_sources.clear()
        if self.scan_mesh is not None:
            self.hide_axes()
            self.enable_lightkit()
        self.clear()
        self.enable_parallel_projection()
        self.live = None
        self.live_actor = None
        self.live_source = None
        self.scan_mesh = None
        self.scan_floor = None
        self.packed_clouds = []

    def fit(self):
        self.view_isometric(render=False)
        self.reset_camera(render=False)
        self.render()

    @staticmethod
    def polydata(points, colors):
        cloud = pv.PolyData(np.ascontiguousarray(points))
        rgb = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
        cloud.point_data['rgb'] = np.ascontiguousarray(rgb)
        return cloud

    def display_cloud(self, points, colors):
        if self.point_density < 100 and len(points):
            count = max(1, len(points) * self.point_density // 100)
            indices = np.linspace(0, len(points) - 1, count, dtype=int)
            points, colors = points[indices], colors[indices]
        return self.polydata(points, colors)

    def add_cloud(self, cloud):
        return self.add_mesh(
            cloud, scalars='rgb', rgb=True, style='points', point_size=self.point_size,
            render_points_as_spheres=self.round_points, reset_camera=False, lighting=False, render=False,
        )

    def set_point_style(self, size, density, rounded):
        resize_cloud = density != self.point_density
        self.point_size, self.point_density, self.round_points = size, density, rounded
        for actor in (self.live_actor, *(entry[0] for entry in self.packed_clouds)):
            if actor is not None:
                actor.GetProperty().SetPointSize(size)
                actor.GetProperty().SetRenderPointsAsSpheres(rounded)
        if resize_cloud:
            if self.live_source is not None:
                self.live.deep_copy(self.display_cloud(*self.live_source))
            for _, mesh, points, colors in self.packed_clouds:
                mesh.deep_copy(self.display_cloud(points, colors))
        self.render()

    def update_scan(self, points, colors):
        if not len(points):
            return
        self.live_source = (points, colors)
        cloud = self.display_cloud(points, colors)
        if self.live is None:
            self.live = cloud
            self.live_actor = self.add_cloud(self.live)
            self.fit()
        else:
            self.live.deep_copy(cloud)
            self.render()

    def update_scan_mesh(self, vertices, triangles):
        faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
        mesh = pv.PolyData(vertices, faces)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        if self.scan_mesh is None:
            self.scan_mesh = mesh
            self.remove_all_lights()
            for position, intensity in (((-.8, 1., 1.4), .88), ((.8, .15, .4), .28), ((.5, .7, -1.), .40)):
                self.add_light(pv.Light(position=position, focal_point=(0, 0, 0),
                                        light_type='camera light', intensity=intensity))
            actor = self.add_mesh(
                mesh, color='#55b8b5', ambient=.21, diffuse=.80, specular=.28, specular_power=22,
                lighting=True,
                reset_camera=False, render=False,
            )
            actor.GetProperty().SetInterpolationToPhong()
            floor = pv.Plane(i_size=1., j_size=1., i_resolution=10, j_resolution=10)
            self.scan_floor = self.add_mesh(floor, style='wireframe', color='#8ca7bc',
                                            opacity=.43, lighting=False, reset_camera=False, render=False)
            self.scan_floor.SetUseBounds(False)
            self.add_axes(line_width=2)
            self.update_scan_floor()
            self.disable_parallel_projection()
            self.fit()
        else:
            self.scan_mesh.copy_from(mesh, deep=False)
            self.update_scan_floor()
            self.renderer.ResetCameraClippingRange()
            self.render()

    def update_scan_floor(self):
        x, y, _ = self.scan_mesh.center
        low_z = self.scan_mesh.bounds[4]
        span = max(*self.scan_mesh.bounds_size, .04)
        self.scan_floor.SetScale(1.55 * span, 1.55 * span, 1.)
        self.scan_floor.SetPosition(x, y, low_z - .035 * span)

    def show_item(self, item):
        self.reset_scene()
        points, colors, discarded = load_clean_cloud(item)
        if self.show_textured_mesh(item.folder, self.model_mode,
                                   body=points if discarded and item.material is None else None) is not None:
            self.fit()
            return
        self.update_scan(points, colors)

    def show_textured_mesh(self, folder, mode, *, body=None, transform=None):
        if mode == 'points':
            return None
        observed = mode == 'observed' and (folder / 'observed.obj').is_file()
        mesh_path = folder / ('observed.obj' if observed else 'model.obj')
        texture_path = folder / ('observed.png' if observed else 'texture.png')
        if not mesh_path.is_file() or not texture_path.is_file():
            return None
        if mesh_path not in self.mesh_sources:
            texture = pv.read_texture(str(texture_path))
            texture.interpolate = True
            self.mesh_sources[mesh_path] = pv.read(str(mesh_path)), texture
        source, texture = self.mesh_sources[mesh_path]
        mesh = source
        if not mesh.n_cells or mesh.active_texture_coordinates is None:
            return None
        if body is not None:
            near_body = cKDTree(body).query(mesh.points)[0] <= .014
            triangles = mesh.triangulate()
            faces = triangles.faces.reshape(-1, 4)[:, 1:]
            keep = near_body[faces].all(axis=1)
            if not keep.any():
                return None
            mesh = triangles.extract_cells(keep).extract_surface(algorithm='dataset_surface')
        if transform is not None:
            # A shallow copy shares vtkPoints. Replace that object for each
            # placement so assigning coordinates cannot move the cached mesh.
            points = pv.vtk_points(transform(mesh.points), deep=False)
            mesh = mesh.copy(deep=False)
            mesh.SetPoints(points)
        return self.add_mesh(mesh, texture=texture, lighting=False, reset_camera=False, render=False)

    def draw_box(self, box_mm):
        width, length, height = np.array(box_mm) / 1000
        floor = pv.Plane(center=(width / 2, length / 2, 0), i_size=width, j_size=length,
                         i_resolution=10, j_resolution=10)
        self.add_mesh(floor, style='wireframe', color='#729ac6', opacity=.45, lighting=False, render=False)
        box = pv.Box(bounds=(0, width, 0, length, 0, height))
        self.add_mesh(box, style='wireframe', color='#3f78b4', line_width=2, lighting=False, render=False)

    def draw_cargo(self, item, transform):
        if item.material is not None:
            actor = self.show_textured_mesh(item.folder, 'model', transform=transform)
            if actor is not None:
                return actor
        points, colors, _ = load_clean_cloud(item)
        points = points.copy()
        points[:, 2] = np.maximum(points[:, 2], 0)
        points = transform(points)
        cloud = self.display_cloud(points, colors)
        actor = self.add_cloud(cloud)
        self.packed_clouds.append((actor, cloud, points, colors))
        return actor

    def show_box(self, box_mm, plan=None):
        self.reset_scene()
        self.draw_box(box_mm)
        if plan is not None:
            for placement in plan.placed:
                actor = self.draw_cargo(placement.item, placement.points_in_box)
                offsets = placement.entry_offsets_m or ((0., 0., box_mm[2] / 1000), (0., 0., 0.))
                self.loading_actors.append((actor, np.asarray(offsets)))
        self.fit()

    def show_container(self, box_mm, plan=None, *, inspect=0, items=()):
        self.reset_scene()
        self.draw_box(box_mm)
        if plan is not None and plan.placed:
            colors = dict.fromkeys(p.carton.key for p in plan.placed)
            colors = {key: CARTON_COLORS[i % len(CARTON_COLORS)] for i, key in enumerate(colors)}
            batches = ceil(len(plan.placed) / 160)
            if inspect:
                selected = plan.placed[inspect - 1]
                others = plan.placed[:inspect - 1] + plan.placed[inspect:]
                if others:
                    self.draw_cartons(others, colors, opacity=.16)
                self.draw_cartons((selected,), colors, opacity=.12)
                items_by_key = {item.key: item for item in items}
                for cargo in selected.carton.packing['placements']:
                    item = items_by_key.get(cargo['item_id'])
                    if item is None:
                        continue
                    rotation = np.asarray(cargo['rotation_matrix'])
                    origin = np.asarray(cargo['origin_mm']) / 1000
                    self.draw_cargo(item, lambda points: selected.points_in_container(points @ rotation.T + origin))
            else:
                for start in range(0, len(plan.placed), batches):
                    group = plan.placed[start:start + batches]
                    actor = self.draw_cartons(group, colors)
                    drop = (box_mm[2] - min(p.start_mm[2] for p in group)) / 1000
                    self.loading_actors.append((actor, np.array([[0., 0., drop], [0., 0., 0.]])))
        self.fit()

    def draw_cartons(self, placements, colors, opacity=1.):
        origins = np.array([p.start_mm for p in placements]) / 1000
        sizes = np.array([p.size_mm for p in placements]) / 1000
        points = origins[:, None] + CORNERS * sizes[:, None]
        faces = QUADS[None, :, :] + 8 * np.arange(len(placements))[:, None, None]
        cells = np.concatenate((np.full((*faces.shape[:2], 1), 4), faces), axis=2)
        mesh = pv.PolyData(points.reshape(-1, 3), cells.ravel())
        mesh.cell_data['rgb'] = np.repeat([colors[p.carton.key] for p in placements], 6, axis=0).astype(np.uint8)
        return self.add_mesh(mesh, scalars='rgb', rgb=True, opacity=opacity, show_edges=True,
                             edge_color='#304357', reset_camera=False, render=False)

    def play_loading(self):
        if not self.loading_actors:
            return
        self.loading_timer.stop()
        for actor, _ in self.loading_actors:
            actor.SetVisibility(False)
            actor.SetPosition(0., 0., 0.)
        self.loading_index = 0
        self.loading_start = monotonic()
        self.loading_timer.start()
        self.advance_loading()

    def advance_loading(self):
        actor, offsets = self.loading_actors[self.loading_index]
        actor.SetVisibility(True)
        duration = min(.75, max(.10, 18 / len(self.loading_actors)))
        fraction = min(1., (monotonic() - self.loading_start) / duration)
        distance = np.r_[0., np.linalg.norm(np.diff(offsets, axis=0), axis=1).cumsum()]
        position = [np.interp(fraction * distance[-1], distance, axis) for axis in offsets.T]
        actor.SetPosition(*position)
        if fraction >= 1.:
            actor.SetPosition(0., 0., 0.)
            self.loading_index += 1
            self.loading_start = monotonic()
            if self.loading_index == len(self.loading_actors):
                self.loading_timer.stop()
        self.renderer.ResetCameraClippingRange()
        self.render()
