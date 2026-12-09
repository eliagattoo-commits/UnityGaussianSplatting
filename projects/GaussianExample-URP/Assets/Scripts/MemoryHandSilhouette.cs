using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR.Hands;

/// <summary>
/// Renders a clean 2-pass Fresnel articulated hand silhouette in Passthrough Mixed Reality
/// using XRHandSubsystem joints, smoothly fading out when switching to Black Box mode
/// or when hands lose tracking.
/// </summary>
public class MemoryHandSilhouette : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private MixedRealityPassthroughSetup passthroughSetup;
    [SerializeField] private Transform xrOrigin;

    [Header("Visibility")]
    [SerializeField] private bool onlyInPassthrough = true;
    [SerializeField] private float fadeSpeed = 10f;

    [Header("Visual Style")]
    [SerializeField] private Color rimColor = new Color(1f, 1f, 1f, 0.96f);
    [SerializeField] private Color fillColor = new Color(0.02f, 0.02f, 0.03f, 0.78f);
    [SerializeField, Range(0.5f, 6f)] private float rimPower = 2.6f;
    [SerializeField] private float jointScaleMultiplier = 1.0f;

    private struct BoneSegment
    {
        public XRHandJointID from;
        public XRHandJointID to;
        public float fallbackRadius;
    }

    private sealed class HandVisualRig
    {
        public GameObject root;
        public Transform palmTransform;
        public readonly List<Transform> boneTransforms = new();
        public readonly List<Transform> jointTransforms = new();
        public float currentAlpha;
    }

    private static readonly BoneSegment[] s_Bones =
    {
        // Thumb
        new BoneSegment { from = XRHandJointID.Wrist, to = XRHandJointID.ThumbMetacarpal, fallbackRadius = 0.015f },
        new BoneSegment { from = XRHandJointID.ThumbMetacarpal, to = XRHandJointID.ThumbProximal, fallbackRadius = 0.012f },
        new BoneSegment { from = XRHandJointID.ThumbProximal, to = XRHandJointID.ThumbDistal, fallbackRadius = 0.010f },
        new BoneSegment { from = XRHandJointID.ThumbDistal, to = XRHandJointID.ThumbTip, fallbackRadius = 0.0085f },

        // Index
        new BoneSegment { from = XRHandJointID.Wrist, to = XRHandJointID.IndexMetacarpal, fallbackRadius = 0.013f },
        new BoneSegment { from = XRHandJointID.IndexMetacarpal, to = XRHandJointID.IndexProximal, fallbackRadius = 0.0105f },
        new BoneSegment { from = XRHandJointID.IndexProximal, to = XRHandJointID.IndexIntermediate, fallbackRadius = 0.009f },
        new BoneSegment { from = XRHandJointID.IndexIntermediate, to = XRHandJointID.IndexDistal, fallbackRadius = 0.008f },
        new BoneSegment { from = XRHandJointID.IndexDistal, to = XRHandJointID.IndexTip, fallbackRadius = 0.007f },

        // Middle
        new BoneSegment { from = XRHandJointID.Wrist, to = XRHandJointID.MiddleMetacarpal, fallbackRadius = 0.013f },
        new BoneSegment { from = XRHandJointID.MiddleMetacarpal, to = XRHandJointID.MiddleProximal, fallbackRadius = 0.0105f },
        new BoneSegment { from = XRHandJointID.MiddleProximal, to = XRHandJointID.MiddleIntermediate, fallbackRadius = 0.009f },
        new BoneSegment { from = XRHandJointID.MiddleIntermediate, to = XRHandJointID.MiddleDistal, fallbackRadius = 0.008f },
        new BoneSegment { from = XRHandJointID.MiddleDistal, to = XRHandJointID.MiddleTip, fallbackRadius = 0.007f },

        // Ring
        new BoneSegment { from = XRHandJointID.Wrist, to = XRHandJointID.RingMetacarpal, fallbackRadius = 0.0125f },
        new BoneSegment { from = XRHandJointID.RingMetacarpal, to = XRHandJointID.RingProximal, fallbackRadius = 0.010f },
        new BoneSegment { from = XRHandJointID.RingProximal, to = XRHandJointID.RingIntermediate, fallbackRadius = 0.0085f },
        new BoneSegment { from = XRHandJointID.RingIntermediate, to = XRHandJointID.RingDistal, fallbackRadius = 0.0075f },
        new BoneSegment { from = XRHandJointID.RingDistal, to = XRHandJointID.RingTip, fallbackRadius = 0.0065f },

        // Little
        new BoneSegment { from = XRHandJointID.Wrist, to = XRHandJointID.LittleMetacarpal, fallbackRadius = 0.012f },
        new BoneSegment { from = XRHandJointID.LittleMetacarpal, to = XRHandJointID.LittleProximal, fallbackRadius = 0.0095f },
        new BoneSegment { from = XRHandJointID.LittleProximal, to = XRHandJointID.LittleIntermediate, fallbackRadius = 0.008f },
        new BoneSegment { from = XRHandJointID.LittleIntermediate, to = XRHandJointID.LittleDistal, fallbackRadius = 0.007f },
        new BoneSegment { from = XRHandJointID.LittleDistal, to = XRHandJointID.LittleTip, fallbackRadius = 0.006f }
    };

    private static readonly XRHandJointID[] s_TrackedJoints =
    {
        XRHandJointID.Wrist,
        XRHandJointID.ThumbMetacarpal, XRHandJointID.ThumbProximal, XRHandJointID.ThumbDistal, XRHandJointID.ThumbTip,
        XRHandJointID.IndexProximal, XRHandJointID.IndexIntermediate, XRHandJointID.IndexDistal, XRHandJointID.IndexTip,
        XRHandJointID.MiddleProximal, XRHandJointID.MiddleIntermediate, XRHandJointID.MiddleDistal, XRHandJointID.MiddleTip,
        XRHandJointID.RingProximal, XRHandJointID.RingIntermediate, XRHandJointID.RingDistal, XRHandJointID.RingTip,
        XRHandJointID.LittleProximal, XRHandJointID.LittleIntermediate, XRHandJointID.LittleDistal, XRHandJointID.LittleTip
    };

    private static readonly int s_RimColorId = Shader.PropertyToID("_RimColor");
    private static readonly int s_FillColorId = Shader.PropertyToID("_FillColor");
    private static readonly int s_RimPowerId = Shader.PropertyToID("_RimPower");
    private static readonly int s_OpacityId = Shader.PropertyToID("_Opacity");

    private static readonly List<XRHandSubsystem> s_HandSubsystems = new();
    private XRHandSubsystem handSubsystem;

    private Material leftHandMat;
    private Material rightHandMat;
    private HandVisualRig leftRig;
    private HandVisualRig rightRig;

    private void Awake()
    {
        if (passthroughSetup == null)
            passthroughSetup = FindFirstObjectByType<MixedRealityPassthroughSetup>(FindObjectsInactive.Include);

        if (xrOrigin == null && Camera.main != null && Camera.main.transform.parent != null)
            xrOrigin = Camera.main.transform.parent;

        Shader shader = Shader.Find("GlimpseOfAMemory/HandSilhouette");
        if (shader == null)
            shader = Resources.Load<Shader>("HandSilhouette");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");

        if (shader == null)
        {
            Debug.LogWarning("MemoryHandSilhouette: HandSilhouette shader not found.", this);
            enabled = false;
            return;
        }

        leftHandMat = CreateSilhouetteMaterial(shader);
        rightHandMat = CreateSilhouetteMaterial(shader);

        leftRig = BuildHandRig("LeftHandSilhouette", leftHandMat);
        rightRig = BuildHandRig("RightHandSilhouette", rightHandMat);
    }

    private void OnDestroy()
    {
        if (leftRig?.root != null)
            Destroy(leftRig.root);
        if (rightRig?.root != null)
            Destroy(rightRig.root);
        if (leftHandMat != null)
            Destroy(leftHandMat);
        if (rightHandMat != null)
            Destroy(rightHandMat);
    }

    private void Update()
    {
        if (handSubsystem == null || !handSubsystem.running)
        {
            s_HandSubsystems.Clear();
            SubsystemManager.GetSubsystems(s_HandSubsystems);
            handSubsystem = s_HandSubsystems.Count > 0 ? s_HandSubsystems[0] : null;
        }

        bool modeAllows = !onlyInPassthrough ||
                          passthroughSetup == null ||
                          passthroughSetup.CurrentMode == MixedRealityPassthroughSetup.EnvironmentMode.Passthrough;

        if (handSubsystem == null || !handSubsystem.running)
        {
            UpdateRigVisibility(leftRig, leftHandMat, false);
            UpdateRigVisibility(rightRig, rightHandMat, false);
            return;
        }

        UpdateHandRig(handSubsystem.leftHand, leftRig, leftHandMat, modeAllows);
        UpdateHandRig(handSubsystem.rightHand, rightRig, rightHandMat, modeAllows);
    }

    private Material CreateSilhouetteMaterial(Shader shader)
    {
        Material mat = new Material(shader);
        mat.SetColor(s_RimColorId, rimColor);
        mat.SetColor(s_FillColorId, fillColor);
        mat.SetFloat(s_RimPowerId, rimPower);
        mat.SetFloat(s_OpacityId, 0f);
        return mat;
    }

    private HandVisualRig BuildHandRig(string rigName, Material mat)
    {
        GameObject root = new GameObject(rigName);
        root.transform.SetParent(transform, false);

        HandVisualRig rig = new HandVisualRig { root = root };

        GameObject palm = CreatePrimitiveNoCollider(PrimitiveType.Sphere, "Palm", root.transform, mat);
        palm.transform.localScale = new Vector3(0.068f, 0.022f, 0.078f);
        rig.palmTransform = palm.transform;

        for (int i = 0; i < s_Bones.Length; i++)
        {
            GameObject bone = CreatePrimitiveNoCollider(PrimitiveType.Capsule, "Bone_" + i, root.transform, mat);
            rig.boneTransforms.Add(bone.transform);
        }

        for (int i = 0; i < s_TrackedJoints.Length; i++)
        {
            GameObject joint = CreatePrimitiveNoCollider(PrimitiveType.Sphere, "Joint_" + i, root.transform, mat);
            rig.jointTransforms.Add(joint.transform);
        }

        root.SetActive(false);
        return rig;
    }

    private static GameObject CreatePrimitiveNoCollider(PrimitiveType type, string name, Transform parent, Material mat)
    {
        GameObject go = GameObject.CreatePrimitive(type);
        go.name = name;
        go.transform.SetParent(parent, false);

        Collider col = go.GetComponent<Collider>();
        if (col != null)
            Destroy(col);

        MeshRenderer renderer = go.GetComponent<MeshRenderer>();
        renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        renderer.sharedMaterial = mat;
        return go;
    }

    private void UpdateHandRig(XRHand hand, HandVisualRig rig, Material mat, bool modeAllows)
    {
        bool active = modeAllows && hand.isTracked;
        UpdateRigVisibility(rig, mat, active);
        if (!active || rig.currentAlpha <= 0.005f)
            return;

        if (rig.palmTransform != null)
        {
            XRHandJoint palm = hand.GetJoint(XRHandJointID.Palm);
            if (palm.TryGetPose(out Pose palmPose))
            {
                rig.palmTransform.position = ToWorldPos(palmPose.position);
                rig.palmTransform.rotation = ToWorldRot(palmPose.rotation);
            }
        }

        for (int i = 0; i < s_Bones.Length; i++)
        {
            BoneSegment seg = s_Bones[i];
            Transform boneTr = rig.boneTransforms[i];

            XRHandJoint fromJoint = hand.GetJoint(seg.from);
            XRHandJoint toJoint = hand.GetJoint(seg.to);

            if (!fromJoint.TryGetPose(out Pose fromPose) || !toJoint.TryGetPose(out Pose toPose))
            {
                boneTr.gameObject.SetActive(false);
                continue;
            }

            Vector3 pA = ToWorldPos(fromPose.position);
            Vector3 pB = ToWorldPos(toPose.position);
            Vector3 delta = pB - pA;
            float len = delta.magnitude;

            if (len < 0.002f)
            {
                boneTr.gameObject.SetActive(false);
                continue;
            }

            if (!boneTr.gameObject.activeSelf)
                boneTr.gameObject.SetActive(true);

            float radius = seg.fallbackRadius;
            if (toJoint.TryGetRadius(out float jointRadius) && jointRadius > 0.002f)
                radius = jointRadius;

            radius *= jointScaleMultiplier;
            float diameter = radius * 2f;

            boneTr.position = (pA + pB) * 0.5f;
            boneTr.rotation = Quaternion.FromToRotation(Vector3.up, delta / len);
            boneTr.localScale = new Vector3(diameter, len * 0.5f, diameter);
        }

        for (int i = 0; i < s_TrackedJoints.Length; i++)
        {
            Transform jointTr = rig.jointTransforms[i];
            XRHandJoint joint = hand.GetJoint(s_TrackedJoints[i]);

            if (!joint.TryGetPose(out Pose pose))
            {
                jointTr.gameObject.SetActive(false);
                continue;
            }

            if (!jointTr.gameObject.activeSelf)
                jointTr.gameObject.SetActive(true);

            float radius = 0.0085f;
            if (joint.TryGetRadius(out float r) && r > 0.002f)
                radius = r;

            float diameter = radius * 2f * jointScaleMultiplier;
            jointTr.position = ToWorldPos(pose.position);
            jointTr.localScale = Vector3.one * diameter;
        }
    }

    private void UpdateRigVisibility(HandVisualRig rig, Material mat, bool shouldShow)
    {
        if (rig == null || rig.root == null)
            return;

        float target = shouldShow ? 1f : 0f;
        rig.currentAlpha = Mathf.Lerp(rig.currentAlpha, target, 1f - Mathf.Exp(-fadeSpeed * Time.deltaTime));

        bool visible = rig.currentAlpha > 0.01f || shouldShow;
        if (rig.root.activeSelf != visible)
            rig.root.SetActive(visible);

        if (mat != null)
        {
            mat.SetColor(s_RimColorId, rimColor);
            mat.SetColor(s_FillColorId, fillColor);
            mat.SetFloat(s_RimPowerId, rimPower);
            mat.SetFloat(s_OpacityId, rig.currentAlpha);
        }
    }

    private Vector3 ToWorldPos(Vector3 localPos)
    {
        return xrOrigin != null ? xrOrigin.TransformPoint(localPos) : localPos;
    }

    private Quaternion ToWorldRot(Quaternion localRot)
    {
        return xrOrigin != null ? xrOrigin.rotation * localRot : localRot;
    }
}
