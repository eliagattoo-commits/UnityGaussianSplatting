using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem.XR;
using UnityEngine.XR;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Interaction.Toolkit.Inputs.Simulation;

/// <summary>
/// Configures the active XR camera for Mixed Reality passthrough or Black Box VR,
/// ensures head-tracking InputActions on TrackedPoseDriver are enabled,
/// disables XRInteractionSimulator on real XR hardware, and manages AR Foundation
/// components cleanly across Editor and Meta Quest.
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

    [Header("Camera")]
    [SerializeField] private Camera targetCamera;
    [SerializeField] private bool clearSkybox = true;
    [SerializeField] private bool disableFog = true;

    [Header("AR Foundation (Device Only)")]
    [SerializeField] private ARSession arSession;
    [SerializeField] private ARCameraManager arCameraManager;
    [SerializeField] private ARInputManager arInputManager;

    private static readonly List<XRSessionSubsystem> s_ActiveSessions = new();
    private static readonly List<XRCameraSubsystem> s_ActiveCameras = new();
    private static readonly List<XRInputSubsystem> s_ActiveInputs = new();

    public EnvironmentMode CurrentMode { get; private set; }

    private void Awake()
    {
        CurrentMode = initialMode;
        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
        ConfigureARComponents();
    }

    private void OnEnable()
    {
        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
    }

    public void SetEnvironmentMode(EnvironmentMode mode)
    {
        CurrentMode = mode;
        ApplyPassthroughCameraSettings();
        ConfigureARComponents();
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
        targetCamera.backgroundColor = CurrentMode == EnvironmentMode.Passthrough
            ? new Color(0f, 0f, 0f, 0f)
            : new Color(0f, 0f, 0f, 1f);

        if (clearSkybox)
            RenderSettings.skybox = null;

        if (disableFog)
            RenderSettings.fog = false;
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

        if (arCameraManager != null)
        {
            bool cameraSupported = isXRDevice || s_ActiveCameras.Count > 0;
            arCameraManager.enabled = cameraSupported && CurrentMode == EnvironmentMode.Passthrough;
        }

        if (arInputManager != null)
            arInputManager.enabled = isXRDevice || s_ActiveInputs.Count > 0;
    }
}
