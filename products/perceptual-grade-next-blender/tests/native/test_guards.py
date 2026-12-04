"""Isolated guard roots and native export, independent of Stage 1/2/3 errors."""
from unittest import TestCase,main
import numpy as np
import bpy
from color_tools.kernel import prepare
from color_tools.kernel.boundary import prepare_boundary
from color_tools.template_build.guard_graph import GuardedSockets,hk_guard,output_guard
from color_tools.template_build import guard_graph
from color_tools.template_build.color_graph import ColorSockets
from color_tools.template_build.graph import Graph,BuiltGrade,count_nodes
from color_tools.perceptual_grade_reference.model import Model
from color_tools.perceptual_grade_reference.responses import signed_hk
from color_tools.perceptual_grade_reference.cube_guard import guard as reference_cube
from color_tools.perceptual_grade_core.model.hk_guard import guard as reference_hk
from tools.perceptual_grade.reports.native import NativeFixture
from tools.perceptual_grade.reports.oracle import exact_boundary, grade_output_metrics, metrics


from tools.perceptual_grade.reports.guard_cases import guard_builder,hk_probes,boundary_probes


class GuardTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared=prepare();p=cls.prepared
        cls.boundary=prepare_boundary(p.fl,p.aw,p.gamma)
        cls.prepared=prepare(boundary=cls.boundary)
        cls.reference=exact_boundary(Model())

    def test_geometry_audit_records_finite_errors(self):
        b=self.boundary;ref=self.reference
        np.testing.assert_allclose(b.matrix,ref.matrix,atol=2e-14,rtol=2e-14)
        self.assertTrue(np.isfinite([b.seed_max_error, b.max_error]).all())
        self.assertGreater(b.probe_count,160000)
        rng=np.random.default_rng(20261029)
        t=np.r_[rng.uniform(.001,.999,30000),np.geomspace(1e-8,.001,1000),1-np.geomspace(1e-7,.001,1000)]
        hue=rng.uniform(-np.pi,np.pi,len(t))
        exact=b.exact(t,hue);actual=b.corrected(t,hue)
        scale=b.response_white*t*(1-t)
        radius_error = float(np.max(abs(scale*(actual-exact))/(1+scale*exact)))
        self.assertTrue(np.isfinite(radius_error))
        # The bracketed preparation root is checked against a separately owned
        # actual-decoder cube projection, not only against itself.
        ids=np.arange(0,30000,937);ja=b.white*t[ids]**b.gamma;c=scale[ids]*exact[ids]
        q=np.column_stack((signed_hk(ja,2*c),2*c*np.cos(hue[ids]),2*c*np.sin(hue[ids])))
        result,_,_=reference_cube(ref,q,ja*ja)
        radius=np.hypot(result[:,1],result[:,2])
        reference_error = float(np.max(abs(radius-c)/(1+c)))
        self.assertTrue(np.isfinite(reference_error))
        print(f'Boundary radius diagnostics: seed={b.seed_max_error:.9g} corrected={radius_error:.9g} '
              f'bracket/reference={reference_error:.9g}',flush=True)

    def test_native_hk_internal_gate(self):
        values,expected,energy=hk_probes()
        for context,mode in ((context,mode) for context in ('shader','compositor') for mode in ('hk','hk_color')):
            fixture=NativeFixture(self.prepared,values,context,builder=guard_builder(mode))
            try: actual=fixture.render()
            finally: fixture.close()
            q_error=metrics(actual['rgb'],expected)['max_normalized']
            print(f'HK {context}/{mode}: coordinates={q_error:.9g} energy={float(np.max(abs(actual["valid"]-energy)/(1+abs(energy)))):.9g}',flush=True)
            self.assertLessEqual(q_error,1e-5)
            self.assertLessEqual(float(np.max(abs(actual['valid']-energy)/(1+abs(energy)))),1e-5)

    def test_native_hk_zero_reference_energy_and_signed_bypass(self):
        values,expected,energy=hk_probes(reference_energy=0.)
        np.testing.assert_array_equal(expected[:3],values[:3,:3])
        np.testing.assert_array_equal(energy[:2],[0.,100.])
        self.assertLess(energy[2],0.)
        self.assertEqual(energy[3],0.)
        for context in ('shader','compositor'):
            for mode in ('hk','hk_color'):
                with self.subTest(context=context,mode=mode):
                    fixture=NativeFixture(self.prepared,values,context,
                        builder=guard_builder(mode,reference_energy=0.))
                    try: actual=fixture.render()
                    finally: fixture.close()
                    self.assertLessEqual(metrics(actual['rgb'],expected)['max_normalized'],1e-5)
                    self.assertLessEqual(float(np.max(abs(actual['valid']-energy)/(1+abs(energy)))),1e-5)
                    np.testing.assert_array_equal(actual['rgb'][:3],values[:3,:3])
                    np.testing.assert_array_equal(actual['valid'][:2],[0.,100.])
                    self.assertEqual(actual['valid'][3],0.)

    def test_native_boundary_faces_and_containment(self):
        b=self.boundary;probes=boundary_probes(b,self.reference)
        values,energy,expected_radius,radial,native=(probes[name] for name in
            ('values','energy','radius','radial','native'))
        self.assertTrue(np.any(radial))
        for space in ('Linear Rec.709','Linear Rec.2020','ACEScg'):
            p=prepare(space=space,boundary=b);adapter=p.from_cones@b.inverse
            expected=native[:,1,None]+(native-native[:,1,None])@adapter.T
            for context in ('shader','compositor'):
                fixture=NativeFixture(p,values,context,builder=guard_builder('boundary'))
                try: actual=fixture.render()
                finally: fixture.close()
                self.assertTrue(np.isfinite(actual['rgb']).all())
                np.testing.assert_array_equal(actual['valid'],1.)
                result=grade_output_metrics(actual['rgb'],dict(rgb=expected,native_rgb=native,
                    to_scene=adapter,face_channels=probes['face_channels']))
                with self.subTest(space=space, context=context):
                    self.assertEqual(result['cube_face_violations'],0,result)
                print(f'Boundary RGB diagnostic {space}/{context}: '
                      f'{result["max_tolerance_ratio"]:.9g} at {result["worst_index"]}',
                      flush=True)
                self.assertLess(actual['stats']['expanded_nodes'],1000)
        for context in ('shader','compositor'):
            fixture=NativeFixture(self.prepared,values,context,builder=guard_builder('boundary_native'))
            try: actual=fixture.render()
            finally: fixture.close()
            np.testing.assert_array_equal(actual['valid'],1.)
            self.assertTrue(np.all((actual['rgb']>=0)&(actual['rgb']<=1024)))
            result=grade_output_metrics(actual['rgb'],dict(rgb=native,native_rgb=native,
                to_scene=np.eye(3),face_channels=probes['face_channels']))
            error=abs(actual['margin']-expected_radius)/(1+expected_radius)
            witness=result['cube_face_worst']['sample']
            print(f'Boundary native {context}: face={result["cube_face_worst"]} '
                  f'input={values[witness].tolist()} radius={actual["margin"][witness]:.12g} '
                  f'reference radius={expected_radius[witness]:.12g} '
                  f'min={float(np.min(actual["rgb"])):.9g} max={float(np.max(actual["rgb"])):.9g}',flush=True)
            with self.subTest(context=context):
                self.assertEqual(result['cube_face_violations'],0,result)
            endpoint=(energy<=0)|(energy>=b.white*b.white)
            self.assertTrue(np.isfinite(error).all())
            np.testing.assert_array_equal(actual['rgb'][endpoint],native[endpoint])
            np.testing.assert_array_equal(actual['margin'][endpoint],0.)

    def test_neutral_fallback_reports_returned_radius(self):
        # Force only the projected trial's legality check to fail. The input
        # rays are outside the cube, so the returned state must be the legal
        # neutral fallback; its radius must not describe the rejected trial.
        b=self.boundary
        energy=.25*b.white*b.white
        angles=np.arange(256)*(2*np.pi/256)
        values=np.column_stack((np.full(256,energy),1e6*np.cos(angles),
                                1e6*np.sin(angles),np.ones(256))).astype(np.float32)
        for context in ('shader','compositor'):
            fixture=NativeFixture(self.prepared,values,context,
                                  builder=guard_builder('boundary_native_fallback'))
            try: actual=fixture.render()
            finally: fixture.close()
            np.testing.assert_array_equal(actual['margin'],0.)
            np.testing.assert_array_equal(actual['valid'],1.)
            np.testing.assert_array_equal(actual['rgb'][:,0],actual['rgb'][:,1])
            np.testing.assert_array_equal(actual['rgb'][:,1],actual['rgb'][:,2])
            self.assertTrue(np.all((actual['rgb']>0)&(actual['rgb']<1024)))
            t=(float(values[0,0])/(b.white*b.white))**(1/(2*b.gamma))
            np.testing.assert_allclose(actual['alpha'],400-b.response_white*t,
                                       rtol=2e-7,atol=0.)



if __name__=='__main__':main()
