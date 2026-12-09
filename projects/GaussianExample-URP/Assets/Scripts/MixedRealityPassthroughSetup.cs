using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem.XR;
using UnityEngine.XR;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Interaction.Toolkit.Inputs.Simulation;

/// <summary>
/// Configures the active XR camera for Mixed Reality passthrough or Black Box VR
/// with smooth alpha transitions, ensures head-tracking InputActions on TrackedPoseDriver
/// are enabled, disables XRInteractionSimulator on real XR hardware, and manages
/// AR Foundation components cleanly across Editor and Meta Quest.
/// </summary>
[DisallowMultipleComponent]
public class MixedRealityPassthroughSetup : MonoBehaviour
{
    public enum EnvironmentMode
    {
        Passthrough = 0,
        BlackBox = 1
    }

    [Header("Environment Mode")]
    [SerializeField] private EnvironmentMode initialMode = EnvironmentMode.Passthrough;
    [SerializeField] private float modeTransitionDuration = 0.6f;

    [Header("Camera")]
    [SerializeField] private Camera targetCamera;
    [SerializeField] private bool clearSkybox = true;
    [SerializeField] private bool disableFog = true;
    [SerializeField] private Color editorPassthroughPreviewColor = new Color(0.16f, 0.17f, 0.20f, 0f);

    [Header("AR Foundation (Device Only)")]
    [SerializeField] private ARSession arSession;
    [SerializeField] private ARCameraManager arCameraManager;
    [SerializeField] private ARInputManager arInputManager;

    [Header("Passthrough Hand Silhouette")]
    [SerializeField] private bool autoCreateHandSilhouette = true;

    [Header("Photobook Photo Recognition")]
    [SerializeField] private bool autoCreatePhotobookRecognizer = true;

    private static readonly List<XRSessionSubsystem> s_ActiveSessions = new();
    private static readonly List<XRCameraSubsystem> s_ActiveCameras = new();
    private static readonly List<XRInputSubsystem> s_ActiveInputs = new();

    private float currentBgAlpha;
    private float targetBgAlpha;
    private bool cameraSubsystemSupported;

    public EnvironmentMode CurrentMode { get; private set; }

    private void Awake()
    {
        CurrentMode = initialMode;
        currentBgAlpha = CurrentMode == EnvironmentMode.Passthrough ? 0f : 1f;
        targetBgAlpha = currentBgAlpha;

        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
        ConfigureARComponents();

        if (autoCreateHandSilhouette && FindFirstObjectByType<MemoryHandSilhouette>(FindObjectsInactive.Include) == null)
            gameObject.AddComponent<MemoryHandSilhouette>();

        if (autoCreatePhotobookRecognizer && FindFirstObjectByType<PhotobookPhotoRecognizer>(FindObjectsInactive.Include) == null)
            gameObject.AddComponent<PhotobookPhotoRecognizer>();
    }

    private void OnEnable()
    {
        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
    }

    private void Update()
    {
        if (Mathf.Approximately(currentBgAlpha, targetBgAlpha))
            return;

        float step = modeTransitionDuration > 0.01f
            ? Time.deltaTime / modeTransitionDuration
            : 1f;

        currentBgAlpha = Mathf.MoveTowards(currentBgAlpha, targetBgAlpha, step);

        if (targetCamera != null)
            targetCamera.backgroundColor = GetBackgroundColor(currentBgAlpha);

        if (CurrentMode == EnvironmentMode.BlackBox && currentBgAlpha >= 0.995f && arCameraManager != null && arCameraManager.enabled)
        {
            arCameraManager.enabled = false;
        }
    }

    public void SetEnvironmentMode(EnvironmentMode mode)
    {
        CurrentMode = mode;
        targetBgAlpha = mode == EnvironmentMode.Passthrough ? 0f : 1f;

        if (mode == EnvironmentMode.Passthrough && arCameraManager != null)
        {
            bool isXRDevice = Application.platform == RuntimePlatform.Android || XRSettings.isDeviceActive;
            if (isXRDevice || cameraSubsystemSupported)
                arCameraManager.enabled = true;
        }

        if (modeTransitionDuration <= 0.01f)
        {
            currentBgAlpha = targetBgAlpha;
            ApplyPassthroughCameraSettings();
            ConfigureARComponents();
        }
    }

    public void ToggleEnvironmentMode()
    {
        SetEnvironmentMode(
            CurrentMode == EnvironmentMode.Passthrough
                ? EnvironmentMode.BlackBox
                : EnvironmentMode.Passthrough
        );
    }

    public void ApplyPassthroughCameraSettings()
    {
        Application.runInBackground = true;

        if (targetCamera == null)
            targetCamera = Camera.main != null ? Camera.main : GetComponentInChildren<Camera>();

        if (targetCamera == null)
        {
            Debug.LogWarning("MixedRealityPassthroughSetup: No target camera found.", this);
            return;
        }

        targetCamera.allowHDR = false;
        targetCamera.clearFlags = CameraClearFlags.SolidColor;
        targetCamera.backgroundColor = GetBackgroundColor(currentBgAlpha);

        if (clearSkybox)
            RenderSettings.skybox = null;

        if (disableFog)
            RenderSettings.fog = false;
    }

    private Color GetBackgroundColor(float alpha)
    {
        if (Application.isEditor && !XRSettings.isDeviceActive)
        {
            Color c = Color.Lerp(editorPassthroughPreviewColor, Color.black, alpha);
            c.a = alpha;
            return c;
        }
        return new Color(0f, 0f, 0f, alpha);
    }

    private void EnsureHeadTrackingEnabled()
    {
        bool isXRDevice = Application.platform == RuntimePlatform.Android || XRSettings.isDeviceActive;

        if (isXRDevice)
        {
            XRInteractionSimulator simulator = FindFirstObjectByType<XRInteractionSimulator>(FindObjectsInactive.Include);
            if (simulator != null && simulator.gameObject.activeSelf)
                simulator.gameObject.SetActive(false);
        }

        if (targetCamera == null)
            return;

        TrackedPoseDriver poseDriver = targetCamera.GetComponent<TrackedPoseDriver>();
        if (poseDriver != null)
        {
            poseDriver.enabled = true;
            poseDriver.positionInput.action?.Enable();
            poseDriver.rotationInput.action?.Enable();
            poseDriver.trackingStateInput.action?.Enable();
        }
    }

    private void ConfigureARComponents()
    {
        bool isXRDevice = Application.platform == RuntimePlatform.Android || XRSettings.isDeviceActive;

        s_ActiveSessions.Clear();
        s_ActiveCameras.Clear();
        s_ActiveInputs.Clear();

        SubsystemManager.GetSubsystems(s_ActiveSessions);
        SubsystemManager.GetSubsystems(s_ActiveCameras);
        SubsystemManager.GetSubsystems(s_ActiveInputs);

        if (arSession == null)
            arSession = FindFirstObjectByType<ARSession>(FindObjectsInactive.Include);

        if (arInputManager == null)
            arInputManager = FindFirstObjectByType<ARInputManager>(FindObjectsInactive.Include);

        if (arCameraManager == null && targetCamera != null)
            arCameraManager = targetCamera.GetComponent<ARCameraManager>();

        if (arSession != null)
            arSession.enabled = isXRDevice || s_ActiveSessions.Count > 0;

        cameraSubsystemSupported = isXRDevice || s_ActiveCameras.Count > 0;
        if (arCameraManager != null)
        {
            arCameraManager.enabled = cameraSubsystemSupported &&
                (CurrentMode == EnvironmentMode.Passthrough || currentBgAlpha < 0.995f);
        }

        if (arInputManager != null)
            arInputManager.enabled = isXRDevice || s_ActiveInputs.Count > 0;
    }
}
