using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

/// <summary>
/// Configures the active XR camera for Mixed Reality passthrough compositing
/// and enables ARSession / ARCameraManager / ARInputManager when running on
/// an XR device (Meta Quest standalone or PCVR Link), while keeping them
/// disabled in macOS Editor Play Mode without a headset.
/// </summary>
[DisallowMultipleComponent]
public class MixedRealityPassthroughSetup : MonoBehaviour
{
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

    private void Awake()
    {
        ApplyPassthroughCameraSettings();
        ConfigureARComponents();
    }

    private void OnEnable()
    {
        ApplyPassthroughCameraSettings();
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

        targetCamera.clearFlags = CameraClearFlags.SolidColor;
        targetCamera.backgroundColor = new Color(0f, 0f, 0f, 0f);

        if (clearSkybox)
            RenderSettings.skybox = null;

        if (disableFog)
            RenderSettings.fog = false;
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
            arCameraManager.enabled = isXRDevice || s_ActiveCameras.Count > 0;

        if (arInputManager != null)
            arInputManager.enabled = isXRDevice || s_ActiveInputs.Count > 0;
    }
}
