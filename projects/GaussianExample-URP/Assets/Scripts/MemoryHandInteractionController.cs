using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR.Hands;
using GaussianSplatting.Runtime;

/// <summary>
/// Makes the Gaussian Splat memory react like fragile floating particles
/// when the user's hands approach or enter the reconstructed space.
/// Uses Meta Quest XR Hand Tracking (no controllers required), with optional
/// Transform fallbacks for Editor testing.
/// </summary>
[DisallowMultipleComponent]
public class MemoryHandInteractionController : MonoBehaviour
{
    [Header("Renderer & Manipulation")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryHandTransformController transformController;
    [SerializeField] private Transform xrOrigin;

    [Header("Editor Fallback Transforms (Optional)")]
    [SerializeField] private Transform leftHandFallback;
    [SerializeField] private Transform rightHandFallback;

    [Header("Particle Repulsion & Fragmentation")]
    [SerializeField] private float interactionRadius = 0.45f;
    [SerializeField] private float pushDistance = 0.22f;
    [SerializeField, Range(0.1f, 1f)] private float fragmentedSplatScale = 0.55f;

    [Header("Propagating Wave")]
    [SerializeField] private float waveFrequency = 18f;
    [SerializeField] private float waveSpeed = 6f;
    [SerializeField] private float waveAmplitude = 0.025f;
    [SerializeField] private float waveRadiusMultiplier = 2.5f;

    [Header("Timing")]
    [SerializeField] private float approachSpeed = 8f;
    [Tooltip("Lower values make splats drift back more slowly after the hand leaves.")]
    [SerializeField] private float returnSpeed = 1.2f;
    [Tooltip("Maximum world-space distance from the splat origin for a hand to disturb it (0 = always active).")]
    [SerializeField] private float maxActiveRange = 0f;

    private struct HandState
    {
        public Vector3 lastLocalPos;
        public float intensity;
        public bool initialized;
    }

    private static readonly List<XRHandSubsystem> s_HandSubsystems = new();
    private XRHandSubsystem handSubsystem;

    private HandState leftState;
    private HandState rightState;
    private float waveTime;

    private void Awake()
    {
        if (splat == null)
            splat = GetComponent<GaussianSplatRenderer>();

        if (transformController == null)
            transformController = GetComponent<MemoryHandTransformController>();

        if (xrOrigin == null)
        {
            if (Camera.main != null && Camera.main.transform.parent != null)
            {
                xrOrigin = Camera.main.transform.parent;
            }
            else
            {
                GameObject rig = GameObject.Find("XR Origin (XR Rig)");
                if (rig != null)
                    xrOrigin = rig.transform;
            }
        }

        if (splat == null)
        {
            Debug.LogError("MemoryHandInteractionController: GaussianSplatRenderer missing.", this);
            enabled = false;
        }
    }

    private void Update()
    {
        if (!splat.HasValidRenderSetup)
            return;

        waveTime += Time.deltaTime;

        bool pauseForManipulation = transformController != null && transformController.IsManipulating;

        Vector3 leftWorldPos = Vector3.zero;
        Vector3 rightWorldPos = Vector3.zero;
        bool leftActive = !pauseForManipulation && TryGetHandWorldPosition(true, leftHandFallback, out leftWorldPos);
        bool rightActive = !pauseForManipulation && TryGetHandWorldPosition(false, rightHandFallback, out rightWorldPos);

        UpdateHandState(leftActive, leftWorldPos, ref leftState);
        UpdateHandState(rightActive, rightWorldPos, ref rightState);

        splat.m_MemoryHand0 = new Vector4(
            leftState.lastLocalPos.x,
            leftState.lastLocalPos.y,
            leftState.lastLocalPos.z,
            leftState.intensity
        );

        splat.m_MemoryHand1 = new Vector4(
            rightState.lastLocalPos.x,
            rightState.lastLocalPos.y,
            rightState.lastLocalPos.z,
            rightState.intensity
        );

        splat.m_MemoryHandParams = new Vector4(
            interactionRadius,
            pushDistance,
            fragmentedSplatScale,
            0f
        );

        splat.m_MemoryHandWave = new Vector4(
            waveFrequency,
            waveSpeed,
            waveAmplitude,
            waveRadiusMultiplier
        );

        if (leftState.intensity > 0.001f || rightState.intensity > 0.001f)
            splat.m_MemoryTime = Mathf.Max(splat.m_MemoryTime, waveTime);
    }

    private bool TryGetHandWorldPosition(bool isLeft, Transform fallback, out Vector3 worldPos)
    {
        if (handSubsystem == null || !handSubsystem.running)
        {
            s_HandSubsystems.Clear();
            SubsystemManager.GetSubsystems(s_HandSubsystems);
            handSubsystem = s_HandSubsystems.Count > 0 ? s_HandSubsystems[0] : null;
        }

        if (handSubsystem != null && handSubsystem.running)
        {
            XRHand hand = isLeft ? handSubsystem.leftHand : handSubsystem.rightHand;
            if (hand.isTracked)
            {
                XRHandJoint palm = hand.GetJoint(XRHandJointID.Palm);
                if (palm.TryGetPose(out Pose pose))
                {
                    worldPos = xrOrigin != null ? xrOrigin.TransformPoint(pose.position) : pose.position;
                    return true;
                }
            }
        }

        if (fallback != null && fallback.gameObject.activeInHierarchy)
        {
            worldPos = fallback.position;
            return true;
        }

        worldPos = Vector3.zero;
        return false;
    }

    private void UpdateHandState(bool active, Vector3 handWorldPos, ref HandState state)
    {
        if (active && maxActiveRange > 0f)
            active = Vector3.Distance(handWorldPos, splat.transform.position) <= maxActiveRange;

        if (active)
        {
            state.lastLocalPos = splat.transform.InverseTransformPoint(handWorldPos);
            state.initialized = true;
            state.intensity = Mathf.Lerp(
                state.intensity,
                1f,
                1f - Mathf.Exp(-approachSpeed * Time.deltaTime)
            );
        }
        else if (state.initialized)
        {
            state.intensity = Mathf.Lerp(
                state.intensity,
                0f,
                1f - Mathf.Exp(-returnSpeed * Time.deltaTime)
            );
        }
    }
}
