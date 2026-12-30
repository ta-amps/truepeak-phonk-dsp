"""GLSL (moderngl, EGL/llvmpipe software GL) raymarched neon tunnel with ribs, corner lines, kick-driven fog pulse and a
feedback buffer (zoom+rotate trails). Rendered at `scale` x frame size then upscaled."""
import numpy as np
from ..graph import Node, register, hex2rgb

FRAG = """
#version 330
uniform vec2 res; uniform float travel, kick, bass, roll, drop; uniform vec2 shake;
uniform vec3 c1, c2, c3, cbg; uniform sampler2D prev; uniform float fb, wind, ribs, zper;
in vec2 uv; out vec4 col;
vec3 W(vec3 p){ p.xy += vec2(sin(p.z*6.2831853/zper)*wind, cos(p.z*12.566371/zper)*wind*.7); return p; }
float map(vec3 p){ p = W(p); float d = 1.7 - max(abs(p.x), abs(p.y*1.25)); return d; }
void main(){
  vec2 q = (uv - .5) * vec2(res.x/res.y, 1.) + shake;
  float cr = cos(roll), sr = sin(roll); q = mat2(cr,-sr,sr,cr) * q;
  vec3 ro = vec3(0.,0., travel), rd = normalize(vec3(q, 0.85));
  float t = 0.; float glow = 0.; vec3 acc = vec3(0.);
  for(int i=0;i<56;i++){
    vec3 p = ro + rd*t; float d = map(p);
    vec3 pw = W(p);
    float rib = abs(fract(pw.z*ribs)-.5);
    float line = .004/ (rib+.004) * smoothstep(1.9, 1.5, abs(d));      // ring light every 1/ribs units
    acc += c2 * line * (.02+.04*kick) * exp(-t*.07);
    if(d < .002) break; t += d*.9; if(t>60.) break;
  }
  vec3 p = ro + rd*t; vec3 pw = W(p); float fog = exp(-t*(.045-.02*bass));
  float rib = abs(fract(pw.z*ribs)-.5);
  float ax = abs(pw.x), ay = abs(pw.y*1.25);
  float corner = smoothstep(.07,.0,abs(ax-ay)); float grid = smoothstep(.04,.0,rib);
  float side = step(ay, ax);                                        // 1 on left/right walls
  vec3 base = mix(cbg, cbg*2.+c1*.06, side);
  vec3 c = base + c1*grid*(.9+1.6*kick) + c3*corner*(.7+1.2*bass);
  c += c2 * smoothstep(.05,.0,abs(pw.x)) * step(0.,-pw.y) * (.5+bass) * .8;   // centre strip on the floor
  c = c*fog + acc;
  c += c3 * pow(max(0., 1.-length(q)*1.2), 3.) * (.18 + .8*drop + .4*kick) * .5; // vanishing-point flare
  // feedback: trails zoom toward centre
  vec2 pu = (uv-.5)*(0.985-.02*kick)+.5; float a = .004*(1.+kick); pu = mat2(cos(a),-sin(a),sin(a),cos(a))*(pu-.5)+.5;
  vec3 pv = texture(prev, pu).rgb;
  c = max(c, pv*fb);
  col = vec4(c, 1.);
}
"""
VERT = "#version 330\nin vec2 pos; out vec2 uv; void main(){ uv = pos*.5+.5; gl_Position = vec4(pos,0.,1.); }"

@register("bg_glsl_tunnel")
class GlslTunnel(Node):
    slot = "background"; backend = "glsl"; cost = "low-med"
    doc = "raymarched neon tunnel + feedback trails; reads ctx.cam travel/roll/shake and audio kick/bass/hat/drop"
    PARAMS = {"scale": (0.5, "render scale vs frame"), "feedback": (0.82, "trail persistence"), "wind": (0.7, "tunnel bend amount"),
              "ribs": (0.5, "ring lights per unit"), "zper": (24.0, "tunnel period (z units); zper*ribs must be an integer for seamless loops"), "c1": ("$palette.c1", ""), "c2": ("$palette.c2", ""), "c3": ("$palette.c3", ""), "bg": ("$palette.bg", "")}
    def prepare(self, ctx):
        import moderngl
        self.ctx_gl = moderngl.create_standalone_context(backend="egl")
        w, h = max(64, int(ctx.W * self.p["scale"])), max(64, int(ctx.H * self.p["scale"])); self.w, self.h = w, h
        gl = self.ctx_gl; self.prog = gl.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vbo = gl.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()); self.vao = gl.simple_vertex_array(self.prog, self.vbo, "pos")
        self.tex = [gl.texture((w, h), 3, dtype="f1") for _ in range(2)]; self.fbo = [gl.framebuffer(t) for t in self.tex]
        for t in self.tex: t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = False
        for f in self.fbo: f.clear(0, 0, 0)
        self.ping = 0; self.last = -1
        u = self.prog; col = lambda k: tuple(float(x) for x in hex2rgb(self.p[k]))
        u["res"].value = (w, h); u["c1"].value = col("c1"); u["c2"].value = col("c2"); u["c3"].value = col("c3"); u["cbg"].value = col("bg")
        u["fb"].value = self.p["feedback"]; u["wind"].value = self.p["wind"]; u["ribs"].value = self.p["ribs"]; u["zper"].value = self.p["zper"]
    def apply(self, ctx, i, canvas):
        u = self.prog; F = ctx.F; c = ctx.cam
        u["travel"].value = float(c["travel"][i]); u["kick"].value = float(F["kick"][i]); u["bass"].value = float(min(1, F["bass"][i]))
        u["drop"].value = float(F["drop"][i])
        u["roll"].value = float(np.radians(c["roll"][i])); u["shake"].value = (float(c["shake_x"][i]), float(c["shake_y"][i]))
        src, dst = self.tex[self.ping], self.fbo[1 - self.ping]
        src.use(0); u["prev"].value = 0; dst.use(); self.vao.render(mode=5)   # TRIANGLE_STRIP
        raw = dst.read(components=3); self.ping = 1 - self.ping
        im = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)[::-1]
        im = cv2.resize(im, (ctx.W, ctx.H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        return self.over(canvas, np.concatenate([im, np.ones_like(im[..., :1])], -1)) if self.blend != "normal" else im
