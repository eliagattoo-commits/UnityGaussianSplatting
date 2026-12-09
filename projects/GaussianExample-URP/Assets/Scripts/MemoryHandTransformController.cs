using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR.Hands;

/// <summary>
/// Allows the user to scale (zoom), position, and optionally rotate the reconstructed
/// Gaussian Splat scene using only their hands (Meta Quest 3 Hand Tracking, no controllers).
/// - 1-hand pinch: move/position the scene.
/// - 2-hand pinch: scale (zoom) and position the scene around the midpoint.
/// When not pinching, the scene remains fixed in world space so the user can walk around inside it.
/// </summary>
[DisallowMultipleComponent]
public class MemoryHandTransformController : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("Transform to scale and position (defaults to this GameObject).")]
    [SerializeField] private Transform targetTransform;
    [Tooltip("XR Origin transform used to convert XRHandSubsystem local poses to world space.")]
    [SerializeField] private Transform xrOrigin;
    [SerializeField] private MemoryPalmMenu palmMenu;
    [SerializeField] private PhotobookPhotoRecognizer photobookRecognizer;

    [Header("Pinch Thresholds (Meters)")]
    [SerializeField] private float pinchStartDistance = 0.032f;
    [SerializeField] private float pinchReleaseDistance = 0.05f;

    [Header("Scale & Smoothing")]
    [SerializeField] private float minScale = 0.15f;
    [SerializeField] private float maxScale = 12.0f;
    [Tooltip("Higher values make 2-hand pinch zooming more responsive (1 = linear, 2 = amplified).")]
    [SerializeField, Range(1f, 4f)] private float scaleSensitivity = 2.0f;
    [SerializeField] private bool allowYRotation = true;
    [SerializeField] private float transformSmoothness = 14f;

    [Header("Visual Feedback (Apple-Style Pinch)")]
    [SerializeField] private bool showPinchFeedback = true;
    [SerializeField] private float pinchDotSize = 0.016f;
    [SerializeField] private Color pinchDotColor = new Color(1f, 1f, 1f, 0.85f);
    [SerializeField] private Color tetherColor = new Color(1f, 1f, 1f, 0.45f);
    [SerializeField] private float feedbackFadeSpeed = 16f;

    private Vector3 defaultPosition;
    private Quaternion defaultRotation;
    private Vector3 defaultScale;

    private static readonly List<XRHandSubsystem> s_HandSubsystems = new();
    private XRHandSubsystem handSubsystem;

    private enum ManipulationMode { None, OneHand, TwoHand }
    private ManipulationMode mode = ManipulationMode.None;

    private bool leftPinching;
    private bool rightPinching;

    // One-hand state
    private Vector3 grabHandStartPos;
    private Vector3 targetStartPos;

    // Two-hand state
    private Vector3 initialMidpoint;
    private float initialHandDistance;
    private float initialHorizontalAngle;
    private Vector3 initialTargetPos;
    private Quaternion initialTargetRot;
    private Vector3 initialTargetScale;

    // Smoothed targets
    private Vector3 desiredPos;
    private Quaternion desiredRot;
    private Vector3 desiredScale;

    // Pinch visual feedback
    private GameObject feedbackRoot;
    private Transform leftDotTransform;
    private Transform rightDotTransform;
    private Material leftDotMat;
    private Material rightDotMat;
    private LineRenderer tetherLine;
    private Material tetherMat;
    private float leftDotWeight;
    private float rightDotWeight;
    private float tetherWeight;

    public bool IsManipulating => mode != ManipulationMode.None;

    private void Awake()
    {
        if (targetTransform == null)
            targetTransform = transform;

        if (palmMenu == null)
            palmMenu = FindFirstObjectByType<MemoryPalmMenu>(FindObjectsInactive.Include);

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

        desiredPos = targetTransform.position;
        desiredRot = targetTransform.rotation;
        desiredScale = targetTransform.localScale;

        defaultPosition = desiredPos;
        defaultRotation = desiredRot;
        defaultScale = desiredScale;

        BuildPinchFeedbackVisuals();
    }

    private void OnDestroy()
    {
        if (feedbackRoot != null)
            Destroy(feedbackRoot);
        if (leftDotMat != null)
            Destroy(leftDotMat);
        if (rightDotMat != null)
            Destroy(rightDotMat);
        if (tetherMat != null)
            Destroy(tetherMat);
    }

    public void ResetTransform()
    {
        mode = ManipulationMode.None;
        desiredPos = defaultPosition;
        desiredRot = defaultRotation;
        desiredScale = defaultScale;
        targetTransform.SetPositionAndRotation(defaultPosition, defaultRotation);
        targetTransform.localScale = defaultScale;
    }

    private void Update()
    {
        if (handSubsystem == null || !handSubsystem.running)
        {
            s_HandSubsystems.Clear();
            SubsystemManager.GetSubsystems(s_HandSubsystems);
            handSubsystem = s_HandSubsystems.Count > 0 ? s_HandSubsystems[0] : null;
        }

        if (handSubsystem == null || !handSubsystem.running)
        {
            UpdatePinchFeedback(false, Vector3.zero, false, Vector3.zero);
            return;
        }

        bool leftValid = TryGetPinchState(handSubsystem.leftHand, ref leftPinching, out Vector3 leftPos);
        bool rightValid = TryGetPinchState(handSubsystem.rightHand, ref rightPinching, out Vector3 rightPos);

        if (photobookRecognizer == null)
            photobookRecognizer = FindFirstObjectByType<PhotobookPhotoRecognizer>(FindObjectsInactive.Include);

        bool menuBusy = (palmMenu != null && palmMenu.IsInteractingWithMenu) ||
                        (photobookRecognizer != null && photobookRecognizer.IsInteractingWithPhoto);
        bool leftActive = !menuBusy && leftValid && leftPinching;
        bool rightActive = !menuBusy && rightValid && rightPinching;

        if (leftActive && rightActive)
        {
            if (mode != ManipulationMode.TwoHand)
                BeginTwoHand(leftPos, rightPos);
            else
                UpdateTwoHand(leftPos, rightPos);
        }
        else if (leftActive || rightActive)
        {
            Vector3 activePos = leftActive ? leftPos : rightPos;
            if (mode != ManipulationMode.OneHand)
                BeginOneHand(activePos);
            else
                UpdateOneHand(activePos);
        }
        else
        {
            mode = ManipulationMode.None;
            desiredPos = targetTransform.position;
            desiredRot = targetTransform.rotation;
            desiredScale = targetTransform.localScale;
            UpdatePinchFeedback(false, leftPos, false, rightPos);
            return;
        }

        float t = 1f - Mathf.Exp(-transformSmoothness * Time.deltaTime);
        targetTransform.position = Vector3.Lerp(targetTransform.position, desiredPos, t);
        targetTransform.rotation = Quaternion.Slerp(targetTransform.rotation, desiredRot, t);
        targetTransform.localScale = Vector3.Lerp(targetTransform.localScale, desiredScale, t);

        UpdatePinchFeedback(leftActive, leftPos, rightActive, rightPos);
    }

    private void BuildPinchFeedbackVisuals()
    {
        Shader shader = Shader.Find("Sprites/Default");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
            return;

        feedbackRoot = new GameObject("PinchFeedbackVisuals");

        leftDotTransform = CreateFeedbackSphere("LeftPinchDot", shader, out leftDotMat);
        rightDotTransform = CreateFeedbackSphere("RightPinchDot", shader, out rightDotMat);

        GameObject lineGo = new GameObject("PinchTetherLine");
        lineGo.transform.SetParent(feedbackRoot.transform, false);
        tetherLine = lineGo.AddComponent<LineRenderer>();
        tetherLine.useWorldSpace = true;
        tetherLine.positionCount = 2;
        tetherLine.startWidth = 0.0025f;
        tetherLine.endWidth = 0.0025f;
        tetherLine.numCapVertices = 4;
        tetherLine.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        tetherLine.receiveShadows = false;
        tetherMat = new Material(shader);
        tetherMat.color = new Color(tetherColor.r, tetherColor.g, tetherColor.b, 0f);
        tetherLine.material = tetherMat;
        tetherLine.enabled = false;
    }

    private Transform CreateFeedbackSphere(string name, Shader shader, out Material mat)
    {
        GameObject go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        go.name = name;
        go.transform.SetParent(feedbackRoot.transform, false);
        go.transform.localScale = Vector3.zero;

        Collider col = go.GetComponent<Collider>();
        if (col != null)
            Destroy(col);

        MeshRenderer renderer = go.GetComponent<MeshRenderer>();
        renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        renderer.receiveShadows = false;

        mat = new Material(shader);
        mat.color = new Color(pinchDotColor.r, pinchDotColor.g, pinchDotColor.b, 0f);
        renderer.sharedMaterial = mat;
        go.SetActive(false);

        return go.transform;
    }

    private void UpdatePinchFeedback(bool leftActive, Vector3 leftPos, bool rightActive, Vector3 rightPos)
    {
        if (feedbackRoot == null)
            return;

        if (!showPinchFeedback)
        {
            if (feedbackRoot.activeSelf)
                feedbackRoot.SetActive(false);
            return;
        }

        if (!feedbackRoot.activeSelf)
            feedbackRoot.SetActive(true);

        float dt = 1f - Mathf.Exp(-feedbackFadeSpeed * Time.deltaTime);

        leftDotWeight = Mathf.Lerp(leftDotWeight, leftActive ? 1f : 0f, dt);
        rightDotWeight = Mathf.Lerp(rightDotWeight, rightActive ? 1f : 0f, dt);
        tetherWeight = Mathf.Lerp(tetherWeight, (leftActive && rightActive) ? 1f : 0f, dt);

        UpdateDotVisual(leftDotTransform, leftDotMat, leftActive, leftPos, leftDotWeight);
        UpdateDotVisual(rightDotTransform, rightDotMat, rightActive, rightPos, rightDotWeight);

        if (tetherLine != null)
        {
            bool showLine = tetherWeight > 0.01f;
            tetherLine.enabled = showLine;
            if (showLine)
            {
                if (leftActive && rightActive)
                {
                    tetherLine.SetPosition(0, leftPos);
                    tetherLine.SetPosition(1, rightPos);
                }
                Color c = tetherColor;
                c.a *= tetherWeight;
                tetherMat.color = c;
            }
        }
    }

    private void UpdateDotVisual(Transform dot, Material mat, bool active, Vector3 worldPos, float weight)
    {
        if (dot == null || mat == null)
            return;

        bool visible = weight > 0.01f;
        if (dot.gameObject.activeSelf != visible)
            dot.gameObject.SetActive(visible);

        if (!visible)
            return;

        if (active)
            dot.position = worldPos;

        dot.localScale = Vector3.one * (pinchDotSize * weight);
        Color c = pinchDotColor;
        c.a *= weight;
        mat.color = c;
    }

    private bool TryGetPinchState(XRHand hand, ref bool isPinching, out Vector3 pinchWorldPos)
    {
        pinchWorldPos = Vector3.zero;
        if (!hand.isTracked)
        {
            isPinching = false;
            return false;
        }

        XRHandJoint thumbTip = hand.GetJoint(XRHandJointID.ThumbTip);
        XRHandJoint indexTip = hand.GetJoint(XRHandJointID.IndexTip);

        if (!thumbTip.TryGetPose(out Pose thumbPose) || !indexTip.TryGetPose(out Pose indexPose))
        {
            isPinching = false;
            return false;
        }

        Vector3 thumbWorld = ToWorld(thumbPose.position);
        Vector3 indexWorld = ToWorld(indexPose.position);
        float dist = Vector3.Distance(thumbWorld, indexWorld);

        if (isPinching)
            isPinching = dist <= pinchReleaseDistance;
        else
            isPinching = dist <= pinchStartDistance;

        pinchWorldPos = (thumbWorld + indexWorld) * 0.5f;
        return true;
    }

    private void BeginOneHand(Vector3 handPos)
    {
        mode = ManipulationMode.OneHand;
        grabHandStartPos = handPos;
        targetStartPos = targetTransform.position;
        desiredPos = targetStartPos;
        desiredRot = targetTransform.rotation;
        desiredScale = targetTransform.localScale;
    }

    private void UpdateOneHand(Vector3 handPos)
    {
        desiredPos = targetStartPos + (handPos - grabHandStartPos);
    }

    private void BeginTwoHand(Vector3 leftPos, Vector3 rightPos)
    {
        mode = ManipulationMode.TwoHand;
        initialMidpoint = (leftPos + rightPos) * 0.5f;
        initialHandDistance = Mathf.Max(0.05f, Vector3.Distance(leftPos, rightPos));
        initialHorizontalAngle = GetHorizontalAngle(leftPos, rightPos);

        initialTargetPos = targetTransform.position;
        initialTargetRot = targetTransform.rotation;
        initialTargetScale = targetTransform.localScale;

        desiredPos = initialTargetPos;
        desiredRot = initialTargetRot;
        desiredScale = initialTargetScale;
    }

    private void UpdateTwoHand(Vector3 leftPos, Vector3 rightPos)
    {
        Vector3 currentMidpoint = (leftPos + rightPos) * 0.5f;
        float currentDistance = Mathf.Max(0.05f, Vector3.Distance(leftPos, rightPos));

        float rawScaleRatio = currentDistance / initialHandDistance;
        float amplifiedRatio = Mathf.Pow(Mathf.Max(0.05f, rawScaleRatio), scaleSensitivity);
        float clampedUniformScale = Mathf.Clamp(initialTargetScale.x * amplifiedRatio, minScale, maxScale);
        float effectiveRatio = clampedUniformScale / Mathf.Max(0.0001f, initialTargetScale.x);
        desiredScale = initialTargetScale * effectiveRatio;

        Quaternion deltaRot = Quaternion.identity;
        if (allowYRotation)
        {
            float currentAngle = GetHorizontalAngle(leftPos, rightPos);
            float deltaYaw = Mathf.DeltaAngle(initialHorizontalAngle, currentAngle);
            deltaRot = Quaternion.Euler(0f, deltaYaw, 0f);
        }
        desiredRot = deltaRot * initialTargetRot;

        // Scale and rotate around the initial midpoint between both hands, then apply midpoint translation
        Vector3 offsetFromPivot = initialTargetPos - initialMidpoint;
        desiredPos = currentMidpoint + deltaRot * (offsetFromPivot * effectiveRatio);
    }

    private Vector3 ToWorld(Vector3 localPos)
    {
        return xrOrigin != null ? xrOrigin.TransformPoint(localPos) : localPos;
    }

    private static float GetHorizontalAngle(Vector3 a, Vector3 b)
    {
        Vector3 dir = b - a;
        return Mathf.Atan2(dir.x, dir.z) * Mathf.Rad2Deg;
    }
}
