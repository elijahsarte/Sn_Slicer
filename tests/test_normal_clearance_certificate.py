import numpy as np
from scipy.spatial.transform import Rotation
from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.collision import CollisionWorld
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import unit
from sn_slicer.normal_clearance import bed_arm_normal_obstruction
from test_sibling_scheduling import stress_machine


def test_obstruction_certificate_agrees_with_actual_fk_boxes_over_the_cone(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(stress_machine());world=CollisionWorld(kin,settings,audit)
        point=np.array([-1.7751861912573277,16.0418643694164,16.85800996244486])
        n=unit([-.07617366211806757,.9649677191768782,-.25106746931073337])
        certificate=bed_arm_normal_obstruction(kin,world,point,n,3.)
        assert certificate is not None
        x=unit(np.cross(n,[1.,0.,0.]));y=np.cross(n,x)
        for azimuth in np.arange(8)*np.pi/4:
            target=n*np.cos(np.deg2rad(3.))+(x*np.cos(azimuth)+y*np.sin(azimuth))*np.sin(np.deg2rad(3.))
            first=unit(np.cross(target,[1.,0.,0.]));second=np.cross(target,first)
            for phi in np.arange(12)*np.pi/6:
                tangent=first*np.cos(phi)+second*np.sin(phi)
                relative=np.column_stack((np.cross(tangent,target),tangent,target))
                for yaw in (0.,90.):
                    bed=Rotation.from_euler('Z',yaw,degrees=True).as_matrix()
                    q=kin.home.copy();q[:3]=bed@point;q[5]=yaw
                    q[6:]=Rotation.from_matrix(bed@relative).as_euler('XYZ',degrees=True)
                    assert not world.check_pose(kin.forward(q),point).clear
        assert bed_arm_normal_obstruction(kin,world,point,[0.,0.,1.],3.) is None
        assert bed_arm_normal_obstruction(kin,world,point+[200,0,0],n,3.) is None
        kin.components['arm'].ignore_collisions_with.append('bed')
        assert bed_arm_normal_obstruction(kin,world,point,n,3.) is None
    finally:audit.close()


def test_certified_obstruction_allows_checked_upright_held_proposal_without_ik(tmp_path,monkeypatch):
    import trimesh
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'certificate','certificate',np.zeros(3)),stress_machine(),settings,audit)
        p.q=np.array([.9947452395722302,-19.04761854058228,13.44930883707735,
                      98.56686368511257,4.46336235714058,-5.185185731911771,0.,0.,0.])
        point=np.array([-1.7751861912573277,16.0418643694164,16.85800996244486])+[.01,0,0]
        normal=unit([-.07617366211806757,.9649677191768782,-.25106746931073337])
        def forbidden(*args,**kwargs):raise AssertionError('Do not search a proven obstructed ordinary cone')
        monkeypatch.setattr(p,'_candidates',forbidden)
        options,mode=next(p._deposition_candidate_groups(point,normal,np.array([1.,0.,0.]),False))
        assert mode=='quality_fallback' and options[0].degraded
        assert p.world.check_pose(options[0].pose,point).clear
        np.testing.assert_array_equal(options[0].pose.q[3:],p.q[3:])
    finally:audit.close()


def test_old_obstructed_quality_cone_cannot_exclude_full_sphere(tmp_path,monkeypatch):
    import trimesh
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'quality-cap','cap',np.zeros(3)),stress_machine(),settings,audit)
        point=np.array([-1.77522784111974,21.614560692132642,16.296212911156534])
        normal=np.array([-.07526274153309094,.9197080739735547,-.38532139624575434])
        assert bed_arm_normal_obstruction(p.kinematics,p.world,point,normal,12.) is not None
        searched=[]
        def capture(*args,**kwargs):
            searched.append(kwargs['limit']);return iter(())
        monkeypatch.setattr(p,'_normal_clearance_groups',capture)
        list(p._deposition_candidate_groups(point,normal,np.array([1.,0.,0.]),False))
        assert searched==[180.]
        assert not p.plan.instructions
    finally:audit.close()


def test_allowed_tcp_lift_prevents_an_incorrect_obstruction_certificate(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(stress_machine());world=CollisionWorld(kin,settings,audit)
        point=np.array([-1.77522784111974,21.614560692132642,16.296212911156534+.06])
        normal=unit([-.07526274153309094,.9197080739735547,-.38532139624575434])
        assert bed_arm_normal_obstruction(kin,world,point,normal,12.) is None
        guide=unit(np.array([0.,0.,1.])-normal*normal[2])
        target=normal*np.cos(np.deg2rad(12.))+guide*np.sin(np.deg2rad(12.))
        x=unit(np.cross(target,[0.,0.,1.]));y=np.cross(target,x)
        q=kin.home.copy();q[:3]=point+[0.,0.,.07]
        q[6:]=Rotation.from_matrix(np.column_stack((x,y,target))).as_euler('XYZ',degrees=True)
        assert np.linalg.norm(q[:3]-point)<settings.position_tolerance
        assert world.check_pose(kin.forward(q),point).clear
    finally:audit.close()
