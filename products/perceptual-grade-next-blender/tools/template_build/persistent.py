"""Fixed-topology native grades with guarded, synchronous parameter updates.

The caller excludes native readers while applying an update.  Preparation is
portable; this module owns no scheduler, global cache, or workflow authority.
"""
from dataclasses import dataclass, fields, replace
import math
import time
from numbers import Real
from types import SimpleNamespace
import numpy as np

from .graph import (Graph, BuiltGrade, AppearanceSockets, DecodeSockets,
                    FLOAT_MAX, TREE_TYPES, _interface, _socket, count_nodes)
from .guard_graph import hk_guard, output_guard, retain_legal_reset


def _active(values):
    return any(value != 0 for row in values for value in row)

from ..kernel.layouts import LAYOUT_SCHEMA
from ..kernel.color_prepare import _validate_color_schema


FIELD_NAMES = ('web_table', 'web_toe_table', 'adaptance_table')


class _Binding:
    """Host value or routing decision; never a per-pixel Python evaluator."""
    def __init__(self, resolve):
        self.resolve = resolve

    def as_pointer(self):
        # Graph caches identify the semantic binding, never its initial value.
        return -id(self)


def _resolve(value, prepared):
    while isinstance(value, _Binding):
        value = value.resolve(prepared)
    return value


def _source_key(value):
    if _socket(value):
        return ('socket', value.as_pointer())
    if isinstance(value, Real):
        return ('scalar', float(value))
    return ('vector', tuple(map(float, value)))


class _Matrix:
    def __init__(self, graph, getter):
        self.graph, self.getter = graph, getter

    def __matmul__(self, right):
        return _Matrix(self.graph, lambda p: self.getter(p) @ right)

    def __iter__(self):
        return iter(tuple(_Binding(lambda p, i=i: tuple(self.getter(p)[i])) for i in range(3)))


class _PersistentGraph(Graph):
    _color_full_topology = True

    def __init__(self, tree, prepared, candidate_identity=None):
        super().__init__(tree, prepared)
        self.candidate_identity = candidate_identity
        self.actual = prepared
        self.bindings = []
        self.binding_links = {}
        self.uniforms = {}
        self.image_slots = {}
        self._bound_cache = None
        self._legacy_safe = False
        tone = SimpleNamespace(active=True)
        for name in ('black', 'span', 'slope', 'high'):
            setattr(tone, name, self.parameter('tone.'+name, lambda p, n=name: getattr(p.tone, n)))
        self.prepared = SimpleNamespace(
            fl=prepared.fl, aw=prepared.aw, gamma=prepared.gamma,
            tone=tone, table=self._table('tone'),
            linear_to_cones=_Matrix(self, lambda p:p.linear_to_cones),
            from_cones=_Matrix(self, lambda p: p.from_cones), boundary=prepared.boundary)
        color = SimpleNamespace(active=True)
        color.anchors = tuple(self.parameter(f'color.anchor_{index}',
            lambda p, index=index: float(p.color.anchors[index])) for index in range(4))
        color.settings = SimpleNamespace(
            adaptance=self.parameter('color.adaptance', lambda p: p.color.settings.adaptance),
            web=self.parameter('color.web', lambda p: p.color.settings.web),
        )
        for name in FIELD_NAMES:
            setattr(color, name, self._table(name))
        self.prepared.color = color

    def _color_setting(self, name):
        return self.parameter('color.' + name,
            lambda p, name=name: getattr(p.color.settings, name))

    def _color_enabled(self, name):
        if name == 'active':
            return self.route(lambda p: p.color.active, 1., 0.)
        if name == 'web':
            return self.route(lambda p: p.color.web_active, 1., 0.)
        if name == 'adaptance':
            return self.route(lambda p: p.color.adaptance_active, 1., 0.)
        if name in ('hue_degrees', 'log_chroma', 'log_scale'):
            return self.route(lambda p, name=name: any(
                value != 0. for row in getattr(p.color.settings.web, name) for value in row), 1., 0.)
        return 0.

    def parameter(self, name, getter):
        if name not in self.uniforms:
            self.uniforms[name] = _Binding(getter)
        return self.uniforms[name]

    def _table(self, name):
        data = self.actual.table if name == 'tone' else getattr(self.actual.color, name)
        if data is None:
            raise ValueError('Persistent grades require full_fields=True preparation')
        table = SimpleNamespace(**vars(data))
        table.domain = self.parameter(name+'.domain', lambda p, n=name:
            p.table.domain if n == 'tone' else getattr(p.color, n).domain)
        self.image_slots[name] = (data, None)
        return table

    def connect(self, value, target):
        if isinstance(value, _Binding):
            record = [value, target, None]
            self.bindings.append(record)
            self._write_binding(record, self.actual)
        else:
            super().connect(value, target)

    def _write_binding(self, record, prepared):
        value, target, previous = record
        source = _resolve(value, prepared)
        key = _source_key(source)
        if key == previous:
            return False
        target_pointer=target.as_pointer()
        link=self.binding_links.pop(target_pointer,None)
        if link is not None:self.tree.links.remove(link)
        if _socket(source):
            self.binding_links[target_pointer]=self.tree.links.new(source, target)
        else:
            target.default_value = source
        record[2] = key
        return True

    def route(self, predicate, yes, no):
        if yes is no:
            return yes
        return _Binding(lambda p: yes if predicate(p) else no)

    def select(self, condition, yes, no):
        if isinstance(condition, _Binding):
            return self.route(lambda p: _resolve(condition, p), yes, no)
        return super().select(condition, yes, no)

    def _bounds(self, prepared):
        key = id(prepared.tone), id(prepared.color)
        if self._bound_cache is None or self._bound_cache[0] != key:
            rho = sum(math.hypot(a, b) for a, b in
                      ((.0582, .1475), (.0258, .0308), (.1347, .0385), (.0289, .0096)))
            ja = 100*(1220/prepared.aw)**prepared.gamma
            c = 1204*(1+rho)/prepared.aw*400*math.hypot(24/11, 4/9)
            source_height = math.hypot(ja, math.sqrt(66*c))
            height = (float(prepared.tone.remap(source_height))
                      * math.sqrt(prepared.tone.maximum_chroma_gain))
            self._bound_cache = key, prepared.color.finite_bounds(height)
        return self._bound_cache[1]

    def bounded(self, *names, limit=2.**120):
        return lambda p: all(math.isfinite(self._bounds(p)[n]) and self._bounds(p)[n] < limit for n in names)

    def _color_bounded(self, *names, limit=2.**120):
        return self._legacy_safe(names,limit) if callable(self._legacy_safe) else self._legacy_safe

    def _legacy(self, safe, function, *args):
        old = self._legacy_safe
        self._legacy_safe = safe
        try:
            return function(*args)
        finally:
            self._legacy_safe = old

    def _packed_image(self, pixels, *, key=None, label='Perceptual Grade coefficients'):
        for name, (table, image) in self.image_slots.items():
            if pixels is table.pixels:
                if image is None:
                    image = self._create_field_image(
                        pixels, key=('persistent', name), label=label,
                    )
                    image['perceptual_grade_nodes_field_role'] = name
                    image['perceptual_grade_nodes_field_schema'] = LAYOUT_SCHEMA
                    self.image_slots[name] = table, image
                # Legacy sample_field retrieves this alias after sampling.
                self.cache[('packed_image', key)] = image
                return image
        image = self._create_field_image(pixels, key=key, label=label)
        if key == 'output_boundary_seed':
            image['perceptual_grade_nodes_field_role'] = 'boundary_seed'
            image['perceptual_grade_nodes_field_schema'] = LAYOUT_SCHEMA
        return image

    def _create_field_image(self, pixels, *, key=None, label='Perceptual Grade coefficients'):
        if self.candidate_identity is not None:
            import bpy

            cache_key = ('packed_image', id(pixels) if key is None else key)
            if cache_key in self.cache:
                return self.cache[cache_key]
            height, width, channels = pixels.shape
            if channels != 4:
                raise ValueError('Packed coefficient data must have four channels')
            owner, revision = self.candidate_identity
            image = bpy.data.images.new(
                '.PG Next Candidate Image %s %s %s' % (owner, revision, label),
                width=width, height=height, alpha=True, float_buffer=True,
            )
            self.images.append(image)
            image['perceptual_grade_next_candidate_owner'] = owner
            image['perceptual_grade_next_candidate_revision'] = revision
            image.colorspace_settings.name = 'Non-Color'
            image.alpha_mode = 'CHANNEL_PACKED'
            image.use_half_precision = False
            image.file_format = 'OPEN_EXR'
            image.pixels.foreach_set(pixels.ravel())
            image.update()
            image.pack()
            self.cache[cache_key] = image
            return image
        return super()._packed_image(pixels, key=key, label=label)

    def matrix(self, vector, matrix):
        if not isinstance(matrix, _Matrix):
            return super().matrix(vector, matrix)
        red, green, blue = self.split(vector)
        column = lambda i: _Binding(lambda p: tuple(matrix.getter(p)[:,i]))
        total = _Binding(lambda p: tuple(math.fsum(map(float,row)) for row in matrix.getter(p)))
        return self.vadd(self.vadd(self.vscale(column(0),self.sub(red,green)),
                                  self.vscale(column(2),self.sub(blue,green))),self.vscale(total,green))

    def tone_chroma_controls(self):
        gains = tuple(self.parameter('tone.chroma.' + name,
            lambda p, index=index: p.tone.chroma_parameters[index])
            for index, name in enumerate(('muted', 'vivid', 'knee')))
        active = self.parameter('tone.chroma.active', lambda p: float(p.tone.chroma_active))
        stops = tuple(self.parameter('tone.chroma.' + name,
            lambda p, index=index: p.tone.chroma_tone[index])
            for index, name in enumerate(('shadow', 'highlight', 'crossover')))
        return (*gains, active, *stops)

    def retain_radial_boundary(self, decoded, source, encoded, guarded):
        """A chroma increase from a point on the same AP1 boundary ray returns that point."""
        def radial_only(prepared):
            web = prepared.color.settings.web
            return (prepared.space == 'ACEScg'
                    and np.array_equal(prepared.linear.xyz_matrix, np.eye(3))
                    and not (prepared.tone.active or prepared.tone.chroma_active
                             or prepared.color.adaptance_active
                             or _active(web.hue_degrees) or _active(web.log_scale))
                    and _active(web.log_chroma))

        red, green, blue = self.split(source)
        low = self.minimum(red, self.minimum(green, blue))
        high = self.maximum(red, self.maximum(green, blue))
        # A signed distance of exactly zero means all three channels are legal
        # and at least one lies on a cube face. Interior and exterior colors
        # must still go through the normal projection.
        distance = self.minimum(low, self.sub(1024., high))
        legal = self.sub(1., self.lt(distance, 0.))
        on_face = self.mul(legal, self.sub(1., self.abs(self.sign(distance))))
        # Keep the guard's black and white endpoint policy. At interior
        # positive J_A, a radial Web edit preserves J_A, hue and H-K energy.
        white = self.cache['prepared_boundary'].white
        interior = self.mul(self.lt(0., encoded.J_A), self.lt(encoded.J_A, white))
        outward = self.lt(encoded.chroma, guarded.chroma)
        retain = self.mul(on_face, self.mul(interior, outward))
        color = self.route(radial_only, self.vselect(retain, source, decoded.color), decoded.color)
        return replace(decoded, color=color)

    def tone_curve(self, state):
        toned = super().tone_curve(state)
        names = ('J_A', 'raw_a', 'raw_b', 'achromatic', 'factor', 'chroma')
        return AppearanceSockets(self, *(self.route(lambda p: p.tone.active,
            getattr(toned, name), getattr(state, name)) for name in names))

    def _color_norm_result(self,a,b):
        direct=self.sqrt(self.madd(a,a,self.mul(b,b)))
        stable=self.hypot(a,b)
        value=self.route(self.bounded('C','pre_adaptance_C',limit=2.**58),direct,stable)
        result,flag=self._color_positive_saturate(value)
        safe=self.bounded('C','pre_adaptance_C')
        return self.route(safe,value,result),self.route(safe,0.,flag)

    def _color_magnitude(self,energy,chroma):
        simple=self.sqrt(self.madd(66.,chroma,self.abs(energy)))
        scale=self.maximum(self.abs(energy),chroma)
        stable=self.mul(self.sqrt(scale),self.sqrt(self.madd(66.,self.div(chroma,scale),self.div(self.abs(energy),scale))))
        return self.route(self.bounded('C','pre_adaptance_C',limit=2.**96),simple,stable)

    def hk_guard(self,state):
        # Both precision variants remain permanently present; native rewiring
        # chooses the same grade-derived policy as the specialized builder.
        safe=self._legacy(True,hk_guard,self,state)
        mixed=self._legacy(lambda names,limit:limit==2.**60,hk_guard,self,state)
        robust=self._legacy(False,hk_guard,self,state)
        small=lambda p:self.bounded('H',limit=2.**28)(p) and self.bounded('energy','C',limit=2.**58)(p)
        square=self.bounded('H',limit=2.**60)
        def choose(a,b,c):return self.route(small,a,self.route(square,b,c))
        return replace(safe,**{n:choose(getattr(safe,n),getattr(mixed,n),getattr(robust,n))
            for n in ('H','a','b','energy','saturated')},chroma_value=choose(safe.chroma,mixed.chroma,robust.chroma),
            ja_value=choose(safe.J_A,mixed.J_A,robust.J_A))


class PersistentGrade:
    """Caller-owned fixed tree. Apply only while native readers are excluded."""
    def __init__(self,graph,built):
        self._graph=graph
        self.tree,self.images,self.helper_groups=built.tree,built.images,built.helper_groups
        self.prepared,self.stats=built.prepared,built.stats
        self.revision=0
        self.valid=True
        self._disposed=False
        self._applying=False
        self._node_ids=tuple(node.as_pointer() for node in self.tree.nodes)
        self._image_ids=tuple(image.as_pointer() for image in self.images)

    def _validate(self,prepared):
        if self.tree.get('perceptual_grade_nodes_schema') != LAYOUT_SCHEMA:
            raise ValueError('Persistent grading layout schema is obsolete; rebuild the tree')
        _validate_color_schema(prepared.color)
        if (prepared.fl,prepared.aw,prepared.gamma)!=(self.prepared.fl,self.prepared.aw,self.prepared.gamma):
            raise ValueError('Persistent grading context cannot change')
        if prepared.boundary is not self.prepared.boundary:
            raise ValueError('Persistent boundary resource cannot change')
        if len(self.tree.nodes)!=self.stats.top_level_nodes:
            raise ValueError('Persistent native node inventory changed')
        if tuple(node.as_pointer() for node in self.tree.nodes)!=self._node_ids:
            raise ValueError('Persistent native node identities changed')
        if tuple(image.as_pointer() for image in self.images)!=self._image_ids:
            raise ValueError('Persistent native image identities changed')
        for name,(original,image) in self._graph.image_slots.items():
            if (tuple(image.size)!=(original.pixels.shape[1],original.pixels.shape[0])
                    or image.colorspace_settings.name!='Non-Color' or image.alpha_mode!='CHANNEL_PACKED'
                    or image.use_half_precision or not image.packed_file):
                raise ValueError('Persistent native field resource changed: '+name)
            table=prepared.table if name=='tone' else getattr(prepared.color,name)
            previous=self.prepared.table if name=='tone' else getattr(self.prepared.color,name)
            if table is previous:
                continue
            if table is None or table.pixels.shape!=original.pixels.shape or table.cells!=original.cells:
                raise ValueError('Persistent field layout changed: '+name)
            if not np.isfinite(table.pixels).all():
                raise ValueError('Persistent field contains nonfinite pixels: '+name)
            if table.pixels.dtype!=np.float32:
                raise ValueError('Persistent field is not float32: '+name)
            for attr in ('segments','segment_cells','semantic_rows','mapping','schema'):
                if getattr(table,attr,None)!=getattr(original,attr,None):
                    raise ValueError('Persistent field layout changed: '+name+'.'+attr)
            if getattr(table,'fields',None)!=getattr(original,'fields',None):
                raise ValueError('Persistent field schema changed: '+name)

    def _write(self,prepared):
        changed=[]
        upload=packing=readback=0.
        for name,(_,image) in self._graph.image_slots.items():
            previous=self.prepared.table if name=='tone' else getattr(self.prepared.color,name)
            table=prepared.table if name=='tone' else getattr(prepared.color,name)
            if table is previous:
                continue
            start=time.perf_counter()
            image.pixels.foreach_set(table.pixels.ravel());image.update()
            upload+=time.perf_counter()-start
            start=time.perf_counter();image.pack();packing+=time.perf_counter()-start
            start=time.perf_counter()
            native=np.empty(table.pixels.size,dtype=np.float32)
            image.pixels.foreach_get(native)
            if not np.array_equal(native.reshape(table.pixels.shape),table.pixels):
                raise RuntimeError('Persistent native image readback failed: '+name)
            if not image.packed_file:
                raise RuntimeError('Persistent native image pack readback failed: '+name)
            readback+=time.perf_counter()-start
            changed.append(name)
        start=time.perf_counter()
        bindings=[]
        for record in self._graph.bindings:
            if self._graph._write_binding(record,prepared):bindings.append(record)
        return changed,bindings,dict(image_upload=upload,image_pack=packing,image_readback=readback,
                                     bindings=time.perf_counter()-start)

    @staticmethod
    def _readback_bindings(records,prepared):
        if not records:return
        targets={record[1].as_pointer() for record in records}
        incoming={}
        for link in records[0][1].id_data.links:
            pointer=link.to_socket.as_pointer()
            if pointer in targets:incoming.setdefault(pointer,[]).append(link.from_socket.as_pointer())
        for value,target,_ in records:
            source=_resolve(value,prepared)
            sources=incoming.get(target.as_pointer(),[])
            if _socket(source):
                if sources!=[source.as_pointer()]:
                    raise RuntimeError('Persistent native link readback failed')
            elif sources or not np.array_equal(np.asarray(target.default_value,dtype=np.float32),np.asarray(source,dtype=np.float32)):
                raise RuntimeError('Persistent native parameter readback failed')

    def _assert_current_bindings(self):
        self._readback_bindings(self._graph.bindings,self.prepared)

    def apply(self,prepared,*,expected_revision):
        started=time.perf_counter()
        if self._disposed or not self.valid:
            raise ValueError('Persistent grade is disposed or requires recovery')
        if self._applying:
            raise ValueError('Persistent grade update is already applying')
        if expected_revision!=self.revision:
            raise ValueError('Persistent grade revision mismatch')
        self._assert_current_bindings()
        self._validate(prepared)
        previous=self.prepared
        self._applying=True
        try:
            changed,bindings,phases=self._write(prepared)
            start=time.perf_counter()
            self._readback_bindings(bindings,prepared)
            self.tree['perceptual_grade_nodes_revision']=self.revision+1
            if self.tree['perceptual_grade_nodes_revision']!=self.revision+1:
                raise RuntimeError('Persistent revision readback failed')
            phases['readback_commit']=time.perf_counter()-start
        except BaseException:
            try:
                # Force restoration of every image: a native write may fail
                # after partially changing an image but before returning.
                for name,(_,image) in self._graph.image_slots.items():
                    table=previous.table if name=='tone' else getattr(previous.color,name)
                    image.pixels.foreach_set(table.pixels.ravel());image.update();image.pack()
                    native=np.empty(table.pixels.size,dtype=np.float32)
                    image.pixels.foreach_get(native)
                    if not np.array_equal(native.reshape(table.pixels.shape),table.pixels):
                        raise RuntimeError('Persistent image rollback readback failed: '+name)
                for record in self._graph.bindings:
                    record[2]=None
                    self._graph._write_binding(record,previous)
                self._readback_bindings(self._graph.bindings,previous)
                self.tree['perceptual_grade_nodes_revision']=self.revision
            except BaseException:
                self.valid=False
            raise
        finally:
            self._applying=False
        self.prepared=prepared;self._graph.actual=prepared;self.revision+=1
        phases['total']=time.perf_counter()-started
        return dict(revision=self.revision,changed_fields=tuple(changed),changed_bindings=len(bindings),phase_seconds=phases)

    def dispose(self,*,unlink=False):
        BuiltGrade(self.tree,self.images,self.helper_groups,self.prepared,self.stats).dispose(unlink=unlink)
        self._disposed=True


def build_persistent(prepared,tree_type='ShaderNodeTree',*,name='Perceptual Grade Persistent',
                     candidate_owner='',candidate_revision=0):
    """Build every optional path and helper image once; never create on apply."""
    if tree_type not in TREE_TYPES:
        raise ValueError('Expected a ShaderNodeTree or CompositorNodeTree')
    _validate_color_schema(prepared.color)
    import bpy
    tree=bpy.data.node_groups.new(name,tree_type)
    candidate_identity = None
    if candidate_owner:
        candidate_identity = (str(candidate_owner), int(candidate_revision))
        tree['perceptual_grade_next_candidate_owner'] = candidate_identity[0]
        tree['perceptual_grade_next_candidate_revision'] = candidate_identity[1]
    graph=None
    try:
        graph=_PersistentGraph(tree,prepared,candidate_identity)
        _interface(tree,'Color','INPUT','NodeSocketColor').default_value=(0,0,0,1)
        if tree_type=='ShaderNodeTree':_interface(tree,'Alpha','INPUT','NodeSocketFloat').default_value=1
        _interface(tree,'Color','OUTPUT','NodeSocketColor')
        for n in ('Alpha','Decode Valid','Pole Margin','Saturated'):_interface(tree,n,'OUTPUT','NodeSocketFloat')
        source=graph.node('NodeGroupInput');output=graph.node('NodeGroupOutput');output.is_active_output=True
        cones=graph.matrix(source.outputs['Color'],graph.prepared.linear_to_cones)
        encoded=graph.encode_cones(cones)
        state=graph.color_and_guard(graph.tone(encoded));decoded=output_guard(graph,state)
        decoded=retain_legal_reset(graph,decoded,source.outputs['Color'],cones,(
            graph.parameter('grade.identity',lambda p: float(p.identity_grade)),
            graph.parameter('grade.native_space',lambda p: float(p.space=='ACEScg'))))
        decoded=graph.retain_radial_boundary(decoded,source.outputs['Color'],encoded,state)
        if tree_type=='CompositorNodeTree':
            separate=graph.node('CompositorNodeSeparateColor');separate.mode='RGB'
            graph.connect(source.outputs['Color'],separate.inputs['Image']);alpha=separate.outputs['Alpha']
            restore=graph.node('CompositorNodeSetAlpha');restore.inputs['Type'].default_value='Replace Alpha'
            graph.connect(decoded.color,restore.inputs['Image']);graph.connect(alpha,restore.inputs['Alpha']);color=restore.outputs['Image']
        else:alpha=source.outputs['Alpha'];color=decoded.color
        for value,n in ((color,'Color'),(alpha,'Alpha'),(decoded.valid,'Decode Valid'),(decoded.pole_margin,'Pole Margin'),(decoded.saturated,'Saturated')):
            graph.connect(value,output.inputs[n])
        for slot,(table,image) in tuple(graph.image_slots.items()):
            if image is None:graph._packed_image(table.pixels,key=('persistent',slot),label=slot)
        tree['perceptual_grade_nodes_schema']=LAYOUT_SCHEMA
        tree['perceptual_grade_nodes_persistent']=True
        tree['perceptual_grade_nodes_revision']=0
        stats=count_nodes(tree,graph.images)
        built=BuiltGrade(tree,tuple(graph.images),tuple(graph.helper_groups),prepared,stats)
        for name,(_,image) in graph.image_slots.items():
            table=prepared.table if name=='tone' else getattr(prepared.color,name)
            current=np.empty(table.pixels.size,dtype=np.float32);image.pixels.foreach_get(current)
            if not np.array_equal(current.reshape(table.pixels.shape),table.pixels):
                raise RuntimeError('Persistent initial field readback failed: '+name)
        PersistentGrade._readback_bindings(graph.bindings,prepared)
        return PersistentGrade(graph,built)
    except BaseException:
        bpy.data.node_groups.remove(tree,do_unlink=True)
        if graph is not None:
            for image in graph.images:
                if not image.users:bpy.data.images.remove(image)
        raise
