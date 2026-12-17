"""Drawing point clouds and meshes on the graphics card (OpenGL 3.3), off screen.

The renderer draws into an off-screen framebuffer and hands back an image, so
the views keep one widget, one way of drawing their overlays and one way of
handling the mouse, whichever renderer draws the scene. Points are kept on the
graphics card per octree node, within a memory budget (least recently drawn
nodes go first); meshes per simplified level, with their texture pages.

Whether the graphics card works is checked once in a separate process
(:func:`probe`), so a broken driver can not take the program down; without a
working OpenGL 3.3 the views draw on the processor instead.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

GL_FLOAT = 0x1406
GL_UNSIGNED_BYTE = 0x1401
GL_POINTS = 0x0000
GL_TRIANGLES = 0x0004
GL_DEPTH_TEST = 0x0B71
GL_PROGRAM_POINT_SIZE = 0x8642
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RGBA32F = 0x8814
GL_RGBA8 = 0x8058
GL_LESS = 0x0201
MAX_TEXTURE = 8192

_PROBE: dict | None = None

POINT_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
uniform mat4 mvp;
uniform mat4 mv;
uniform float psize;
uniform int mode;          // 0 colours, 1 height, 2 class
uniform float zlo;
uniform float zhi;
uniform vec3 lut[32];
out vec3 c;
out float depth;
vec3 ramp(float t) {
    const vec3 s0 = vec3(48, 18, 140) / 255.0, s1 = vec3(40, 110, 200) / 255.0, s2 = vec3(40, 180, 160) / 255.0;
    const vec3 s3 = vec3(150, 210, 80) / 255.0, s4 = vec3(250, 200, 50) / 255.0, s5 = vec3(240, 80, 40) / 255.0;
    t = clamp(t, 0.0, 1.0) * 5.0;
    if (t < 1.0) return mix(s0, s1, t);
    if (t < 2.0) return mix(s1, s2, t - 1.0);
    if (t < 3.0) return mix(s2, s3, t - 2.0);
    if (t < 4.0) return mix(s3, s4, t - 3.0);
    return mix(s4, s5, t - 4.0);
}
void main() {
    gl_Position = mvp * vec4(pos, 1.0);
    depth = -(mv * vec4(pos, 1.0)).z;
    gl_PointSize = psize;
    if (mode == 1) c = ramp((pos.z - zlo) / max(zhi - zlo, 1e-9));
    else if (mode == 2) { int k = int(col.a * 255.0 + 0.5) & 31; c = lut[k]; }
    else c = col.rgb;  // normalised to 0..1 by the attribute setup
}
"""

POINT_FS = """#version 330 core
in vec3 c;
in float depth;
uniform int round_points;
out vec4 o;
void main() {
    if (round_points == 1 && length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
    o = vec4(c, depth);
}
"""

QUAD_VS = """#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

EDL_FS = """#version 330 core
in vec2 uv;
uniform sampler2D scene;
uniform vec2 px;
uniform float strength;
uniform vec3 background;
out vec4 o;
void main() {
    vec4 s = texture(scene, uv);
    if (s.a <= 0.0) { o = vec4(background, 1.0); return; }
    if (strength <= 0.0) { o = vec4(s.rgb, 1.0); return; }
    float l = log2(s.a);
    float acc = 0.0;
    vec2 d[8] = vec2[](vec2(2, 0), vec2(-2, 0), vec2(0, 2), vec2(0, -2),
                       vec2(1, 1), vec2(-1, -1), vec2(1, -1), vec2(-1, 1));
    for (int i = 0; i < 8; i++) {
        float n = texture(scene, uv + d[i] * px).a;
        if (n > 0.0) acc += max(0.0, l - log2(n));
    }
    float shade = exp(-strength * 60.0 * acc / 8.0);
    o = vec4(s.rgb * shade, 1.0);
}
"""

MESH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec2 tex;
layout(location = 2) in vec4 col;
uniform mat4 mvp;
uniform mat4 mv;
out vec2 t;
out vec3 c;
out vec3 p;
void main() {
    gl_Position = mvp * vec4(pos, 1.0);
    p = (mv * vec4(pos, 1.0)).xyz;
    t = tex;
    c = col.rgb;
}
"""

MESH_FS = """#version 330 core
in vec2 t;
in vec3 c;
in vec3 p;
uniform sampler2D page;
uniform int textured;
uniform int shading;
out vec4 o;
void main() {
    vec3 base = textured == 1 ? texture(page, t).rgb : c;
    if (textured == 0 || shading == 1) {
        vec3 n = normalize(cross(dFdx(p), dFdy(p)));
        float k = abs(dot(n, normalize(-p)));
        base *= (textured == 1 ? 0.55 + 0.45 * k : 0.35 + 0.65 * k);
    }
    o = vec4(base, 1.0);
}
"""


class Unavailable(RuntimeError):
    """OpenGL 3.3 can not be used here."""


# -- checking the graphics card -------------------------------------------------------------------
PROBE_FLAG = "--probe-gl"  # the installed application runs only the check with this argument


def _probe_main(out: str | None = None) -> None:  # pragma: no cover - runs in the probe process
    """Try OpenGL 3.3 and write the answer to the file ``out`` (an application without a console window
    has no standard output), or print it."""
    from PySide6.QtGui import QGuiApplication

    QGuiApplication(sys.argv[:1])
    try:
        r = Renderer()
        info = {"ok": True, "renderer": r.name, "version": r.version}
        r.close()
    except Exception as exc:  # noqa: BLE001
        info = {"ok": False, "error": str(exc)}
    text = "TOPOLUX_GL " + json.dumps(info)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text, flush=True)


def probe_command(out: str) -> list[str]:
    """The command that checks OpenGL in a separate process and writes the answer to ``out``."""
    if getattr(sys, "frozen", False):
        # the installed bundle: the program is the application itself, not a Python interpreter
        return [sys.executable, PROBE_FLAG, out]
    return [sys.executable, "-c", f"from topolux.view.gl import _probe_main; _probe_main({out!r})"]


def probe(timeout: float = 30.0) -> dict:
    """``{"ok": bool, "renderer": name, ...}``: whether OpenGL 3.3 works, checked once in a separate process."""
    global _PROBE
    if _PROBE is not None:
        return _PROBE
    import tempfile

    from topolux.core import proc

    if os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in ("offscreen", "minimal"):
        _PROBE = {"ok": False, "error": "no display"}
        return _PROBE
    with tempfile.TemporaryDirectory(prefix="topolux-gl-") as tmp:
        out = Path(tmp) / "probe.txt"
        try:
            r = proc.run(probe_command(str(out)), capture_output=True, text=True, timeout=timeout)
            text = out.read_text(encoding="utf-8") if out.exists() else ""
            line = next((ln for ln in text.splitlines() if ln.startswith("TOPOLUX_GL ")), None)
            _PROBE = json.loads(line[11:]) if line else {"ok": False, "error": (r.stderr or "no answer")[-300:]}
        except Exception as exc:  # noqa: BLE001 - a crash or a hang means no
            _PROBE = {"ok": False, "error": str(exc)}
    if _PROBE.get("ok"):
        log.info("drawing on the graphics card: %s (OpenGL %s)", _PROBE.get("renderer"), _PROBE.get("version"))
    else:
        log.info("drawing on the processor: %s", _PROBE.get("error"))
    return _PROBE


def matrices(eye, rotation, focal: float, width: int, height: int, near: float, far: float):
    """Model-view and projection (column vectors, as 4 x 4 arrays) for a camera at ``eye`` with
    ``rotation`` rows right, down, forward (the computer-vision convention) and ``focal`` in pixels."""
    R = np.diag([1.0, -1.0, -1.0]) @ np.asarray(rotation, np.float64)
    mv = np.eye(4)
    mv[:3, :3] = R
    mv[:3, 3] = -R @ np.asarray(eye, np.float64)
    P = np.zeros((4, 4))
    P[0, 0] = focal / (width / 2)
    P[1, 1] = focal / (height / 2)
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2 * far * near / (far - near)
    P[3, 2] = -1.0
    return mv, P


def _qmat(m: np.ndarray):
    from PySide6.QtGui import QMatrix4x4

    return QMatrix4x4([float(v) for v in np.asarray(m, np.float64).ravel()])


class Renderer:
    """One OpenGL context with its programs, buffers and textures; images come back as ``QImage``."""

    def __init__(self):
        from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        self.ctx = QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise Unavailable("no OpenGL context")
        got = self.ctx.format()
        if (got.majorVersion(), got.minorVersion()) < (3, 3):
            raise Unavailable(f"OpenGL {got.majorVersion()}.{got.minorVersion()} is older than 3.3")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(got)
        self.surface.create()
        if not self.ctx.makeCurrent(self.surface):
            raise Unavailable("the OpenGL context can not be used")
        self.f = self.ctx.functions()
        self.name = str(self.f.glGetString(0x1F01))
        self.version = str(self.f.glGetString(0x1F02))

        def program(vs, fs):
            p = QOpenGLShaderProgram()
            if not (p.addShaderFromSourceCode(QOpenGLShader.Vertex, vs)
                    and p.addShaderFromSourceCode(QOpenGLShader.Fragment, fs) and p.link()):
                raise Unavailable("shader: " + p.log())
            return p

        self.points_prog = program(POINT_VS, POINT_FS)
        self.edl_prog = program(QUAD_VS, EDL_FS)
        self.mesh_prog = program(MESH_VS, MESH_FS)
        from PySide6.QtOpenGL import QOpenGLVertexArrayObject

        self._quad = QOpenGLVertexArrayObject()
        self._quad.create()
        self._fbo = None
        self._out = None
        self._size = None
        self._nodes: OrderedDict = OrderedDict()  # (cloud id, node) -> (buffer, vao, count, bytes)
        self._node_bytes = 0
        self._meshes: OrderedDict = OrderedDict()  # id(mesh) -> (mesh, [(buffer, vao)], ranges, bytes)
        self._textures: dict = {}  # (id(pages), page) -> texture
        self.memory = 1024 * 1024 * 1024
        self.ctx.doneCurrent()

    # -- framebuffers ---------------------------------------------------------------------------
    def _begin(self, width: int, height: int):
        from PySide6.QtCore import QSize
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat

        if not self.ctx.makeCurrent(self.surface):
            raise Unavailable("the OpenGL context was lost")
        if self._size != (width, height):
            ff = QOpenGLFramebufferObjectFormat()
            ff.setAttachment(QOpenGLFramebufferObject.Depth)
            ff.setInternalTextureFormat(GL_RGBA32F)
            self._fbo = QOpenGLFramebufferObject(QSize(width, height), ff)
            fo = QOpenGLFramebufferObjectFormat()
            fo.setAttachment(QOpenGLFramebufferObject.Depth)
            fo.setInternalTextureFormat(GL_RGBA8)
            self._out = QOpenGLFramebufferObject(QSize(width, height), fo)
            if not (self._fbo.isValid() and self._out.isValid()):
                raise Unavailable("no off-screen framebuffer")
            self._size = (width, height)
        self.f.glViewport(0, 0, width, height)

    def _finish(self):
        img = self._out.toImage()
        self.ctx.doneCurrent()
        return img

    # -- points ---------------------------------------------------------------------------------
    def _node_buffer(self, cloud, node: int):
        from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLVertexArrayObject

        key = (id(cloud), int(node))
        hit = self._nodes.get(key)
        if hit is not None:
            self._nodes.move_to_end(key)
            return hit
        xyz, rgb, cls = cloud.read(node)
        rec = np.empty(len(xyz), [("p", "<f4", 3), ("c", "u1", 4)])
        rec["p"] = xyz
        rec["c"][:, :3] = rgb
        rec["c"][:, 3] = cls
        vao = QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        buf.bind()
        raw = rec.tobytes()
        buf.allocate(raw, len(raw))
        p = self.points_prog
        p.enableAttributeArray(0)
        p.setAttributeBuffer(0, GL_FLOAT, 0, 3, 16)
        p.enableAttributeArray(1)
        p.setAttributeBuffer(1, GL_UNSIGNED_BYTE, 12, 4, 16)
        vao.release()
        entry = (buf, vao, len(rec), len(raw))
        self._nodes[key] = entry
        self._node_bytes += len(raw)
        self._evict()
        return entry

    def _evict(self, keep: set | None = None):
        while self._node_bytes > self.memory * 0.75 and len(self._nodes) > 1:
            key, (buf, vao, _, nbytes) = next(iter(self._nodes.items()))
            if keep and key in keep:
                break
            self._nodes.popitem(last=False)
            vao.destroy()
            buf.destroy()
            self._node_bytes -= nbytes

    def resident(self, cloud, nodes) -> list[int]:
        """The nodes among ``nodes`` that are on the graphics card already."""
        return [k for k in nodes if (id(cloud), int(k)) in self._nodes]

    def render_points(self, cloud, nodes, eye, rotation, focal: float, width: int, height: int, *,
                      point_size: int = 2, round_points: bool = False, mode: str = "rgb", zrange=(0.0, 1.0),
                      lut=None, edl: float = 1.0, background=(11, 17, 18)):
        """Image of the octree nodes ``nodes`` of ``cloud``; ``eye`` relative to ``cloud.center``."""
        self._begin(width, height)
        lo, hi = cloud.bounds
        rel = np.abs(np.r_[lo, hi].reshape(2, 3) - cloud.center - np.asarray(eye)).max(axis=0)
        far = float(np.linalg.norm(rel)) * 1.05 + 1.0
        near = max(far * 1e-5, 1e-3)
        mv, P = matrices(eye, rotation, focal, width, height, near, far)
        f = self.f
        self._fbo.bind()
        f.glClearColor(0.0, 0.0, 0.0, 0.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        f.glEnable(GL_DEPTH_TEST)
        f.glDepthFunc(GL_LESS)
        f.glEnable(GL_PROGRAM_POINT_SIZE)
        p = self.points_prog
        p.bind()
        p.setUniformValue("mvp", _qmat(P @ mv))
        p.setUniformValue("mv", _qmat(mv))
        p.setUniformValue1f("psize", float(point_size))
        p.setUniformValue1i("round_points", 1 if round_points else 0)
        p.setUniformValue1i("mode", {"rgb": 0, "height": 1, "class": 2}.get(mode, 0))
        p.setUniformValue1f("zlo", float(zrange[0]))
        p.setUniformValue1f("zhi", float(zrange[1]))
        if lut is not None:
            from PySide6.QtGui import QVector3D

            for i in range(32):
                r, g, b = (float(v) / 255.0 for v in lut[i])
                p.setUniformValue(f"lut[{i}]", QVector3D(r, g, b))
        wanted = {(id(cloud), int(k)) for k in nodes}
        for k in nodes:
            _, vao, count, _ = self._node_buffer(cloud, k)
            vao.bind()
            f.glDrawArrays(GL_POINTS, 0, count)
            vao.release()
        self._evict(wanted)
        p.release()
        self._fbo.release()
        self._compose(width, height, edl, background)
        return self._finish()

    def _compose(self, width, height, edl, background):
        f = self.f
        self._out.bind()
        f.glDisable(GL_DEPTH_TEST)
        e = self.edl_prog
        e.bind()
        f.glActiveTexture(GL_TEXTURE0)
        f.glBindTexture(GL_TEXTURE_2D, self._fbo.texture())
        e.setUniformValue1i("scene", 0)
        from PySide6.QtGui import QVector2D, QVector3D

        e.setUniformValue("px", QVector2D(1.0 / width, 1.0 / height))
        e.setUniformValue1f("strength", float(edl))
        e.setUniformValue("background", QVector3D(*(float(v) / 255.0 for v in background)))
        self._quad.bind()
        f.glDrawArrays(GL_TRIANGLES, 0, 3)
        self._quad.release()
        e.release()
        self._out.release()

    # -- meshes ---------------------------------------------------------------------------------
    def mesh_bytes(self, mesh) -> int:
        return int(mesh.n_faces) * 3 * 24

    def _mesh_buffers(self, mesh, textured: bool):
        from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLVertexArrayObject

        key = (id(mesh), textured)
        hit = self._meshes.get(key)
        if hit is not None and hit[0] is mesh:
            self._meshes.move_to_end(key)
            return hit
        V = mesh.vertices.astype(np.float32)
        F = mesh.faces
        has_tex = textured and mesh.uv is not None and mesh.page is not None and len(mesh.pages) > 0
        page = mesh.page if has_tex else np.full(len(F), -1, np.int32)
        order = np.argsort(page, kind="stable")
        rec = np.zeros((len(F), 3), [("p", "<f4", 3), ("t", "<f4", 2), ("c", "u1", 4)])
        rec["p"] = V[F[order]]
        if has_tex:
            rec["t"] = mesh.uv[order]
        if mesh.colors is not None:
            rec["c"][:, :, :3] = mesh.colors[order][:, None, :]
        else:
            rec["c"][:, :, :3] = 170
        ps = page[order]
        bounds = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]]) if len(ps) else np.zeros(0, int)
        ranges = [(int(ps[a]), int(a), int((bounds[i + 1] if i + 1 < len(bounds) else len(ps)) - a))
                  for i, a in enumerate(bounds)]
        vao = QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        buf.bind()
        raw = rec.tobytes()
        buf.allocate(raw, len(raw))
        m = self.mesh_prog
        m.enableAttributeArray(0)
        m.setAttributeBuffer(0, GL_FLOAT, 0, 3, 24)
        m.enableAttributeArray(1)
        m.setAttributeBuffer(1, GL_FLOAT, 12, 2, 24)
        m.enableAttributeArray(2)
        m.setAttributeBuffer(2, GL_UNSIGNED_BYTE, 20, 4, 24)
        vao.release()
        entry = (mesh, buf, vao, ranges, len(raw))
        self._meshes[key] = entry
        while sum(e[4] for e in self._meshes.values()) > self.memory * 0.75 and len(self._meshes) > 1:
            _, old = self._meshes.popitem(last=False)
            old[2].destroy()
            old[1].destroy()
        return entry

    def _texture(self, pages, i: int):
        from PySide6.QtGui import QImage
        from PySide6.QtOpenGL import QOpenGLTexture

        key = (id(pages), i)
        tex = self._textures.get(key)
        if tex is not None:
            return tex
        a = np.ascontiguousarray(pages[i], np.uint8)
        h, w = a.shape[:2]
        img = QImage(a.data, w, h, a.strides[0], QImage.Format_RGB888).copy()
        if max(w, h) > MAX_TEXTURE:
            img = img.scaled(min(w, MAX_TEXTURE), min(h, MAX_TEXTURE))
        # image rows top down, texture rows bottom up
        if hasattr(img, "flipped"):
            from PySide6.QtCore import Qt

            img = img.flipped(Qt.Orientation.Vertical)
        else:
            img = img.mirrored(False, True)
        tex = QOpenGLTexture(img)
        tex.setMinificationFilter(QOpenGLTexture.LinearMipMapLinear)
        tex.setMagnificationFilter(QOpenGLTexture.Linear)
        tex.setWrapMode(QOpenGLTexture.ClampToEdge)
        self._textures[key] = tex
        return tex

    def render_mesh(self, mesh, eye, rotation, focal: float, width: int, height: int, *, textured: bool = True,
                    shading: bool = False, background=(11, 17, 18), near: float = 0.01):
        """Image of a :class:`topolux.draw3d.MeshIndex`; ``eye`` relative to ``mesh.offset``."""
        self._begin(width, height)
        lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
        rel = np.abs(np.r_[lo, hi].reshape(2, 3) - np.asarray(eye)).max(axis=0)
        far = float(np.linalg.norm(rel)) * 1.05 + 1.0
        near = max(near, far * 1e-6)
        mv, P = matrices(eye, rotation, focal, width, height, near, far)
        f = self.f
        self._out.bind()
        f.glClearColor(*(float(v) / 255.0 for v in background), 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        f.glEnable(GL_DEPTH_TEST)
        f.glDepthFunc(GL_LESS)
        m = self.mesh_prog
        m.bind()
        m.setUniformValue("mvp", _qmat(P @ mv))
        m.setUniformValue("mv", _qmat(mv))
        m.setUniformValue1i("page", 0)
        m.setUniformValue1i("shading", 1 if shading else 0)
        _, _, vao, ranges, _ = self._mesh_buffers(mesh, textured)
        vao.bind()
        f.glActiveTexture(GL_TEXTURE0)
        for page, start, count in ranges:
            if page >= 0:
                self._texture(mesh.pages, page).bind()
                m.setUniformValue1i("textured", 1)
            else:
                m.setUniformValue1i("textured", 0)
            f.glDrawArrays(GL_TRIANGLES, start * 3, count * 3)
        vao.release()
        m.release()
        self._out.release()
        return self._finish()

    def forget_mesh(self, mesh=None) -> None:
        """Free the buffers of a mesh (or of every mesh) and of the texture pages no longer used."""
        if not self.ctx.makeCurrent(self.surface):
            return
        for key in list(self._meshes):
            entry = self._meshes[key]
            if mesh is None or entry[0] is mesh:
                del self._meshes[key]
                entry[2].destroy()
                entry[1].destroy()
        if mesh is None:
            for t in self._textures.values():
                t.destroy()
            self._textures.clear()
        self.ctx.doneCurrent()

    def forget_cloud(self, cloud=None) -> None:
        if not self.ctx.makeCurrent(self.surface):
            return
        for key in list(self._nodes):
            if cloud is None or key[0] == id(cloud):
                buf, vao, _, nbytes = self._nodes.pop(key)
                vao.destroy()
                buf.destroy()
                self._node_bytes -= nbytes
        self.ctx.doneCurrent()

    def close(self) -> None:
        try:
            self.forget_cloud()
            self.forget_mesh()
            if self.ctx.makeCurrent(self.surface):
                self._fbo = self._out = None
                self._quad.destroy()
                self.ctx.doneCurrent()
        except Exception:  # noqa: BLE001 - closing anyway
            pass


_SHARED: Renderer | None = None
_FAILED = False


def shared(memory_mb: int | None = None) -> Renderer | None:
    """The one renderer of this process, or None when the graphics card can not be used."""
    global _SHARED, _FAILED
    if _SHARED is None and not _FAILED:
        if not probe().get("ok"):
            _FAILED = True
            return None
        try:
            _SHARED = Renderer()
            import atexit

            atexit.register(_SHARED.close)
        except Exception as exc:  # noqa: BLE001
            log.warning("drawing on the processor: %s", exc)
            _FAILED = True
            return None
    if _SHARED is not None and memory_mb:
        _SHARED.memory = int(memory_mb) * 1024 * 1024
    return _SHARED


def mark_failed(exc: BaseException) -> None:
    """Stop using the graphics card for the rest of the session (after a drawing error)."""
    global _SHARED, _FAILED
    log.warning("drawing on the processor from now on: %s", exc)
    _FAILED = True
    _SHARED = None


def fov_focal(height: int, fov_deg: float) -> float:
    return (height / 2) / math.tan(math.radians(fov_deg) / 2)
