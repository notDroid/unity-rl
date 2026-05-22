using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;

public class FloorIsLavaAgent : Agent
{
    [Header("Movement")]
    public float moveSpeed = 2f;
    public float jumpForce = 7f;

    [Header("References")]
    public PlatformArea area;

    private Rigidbody rb;
    private bool isGrounded;
    private bool hasJumped;
    private float prevDistToGoal;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
    }

    public override void OnEpisodeBegin()
    {
        Debug.Log("OnEpisodeBegin called");
        Debug.Log("Area: " + area);
        Debug.Log("Start: " + area?.startPlatform);
        Debug.Log("End: " + area?.endPlatform);

        area.ResetArea();

        Transform start = area.startPlatform;
        transform.localPosition = new Vector3(
            start.localPosition.x,
            start.localPosition.y + 1.5f,
            start.localPosition.z
        );
        rb.velocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        hasJumped = false;
        prevDistToGoal = Vector3.Distance(transform.localPosition, area.endPlatform.localPosition);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Transform end  = area.endPlatform;
        Transform next = GetNextPlatform();

        // Agent state (7)
        sensor.AddObservation(transform.localPosition);  // position (3)
        sensor.AddObservation(rb.velocity);              // velocity (3)
        sensor.AddObservation(isGrounded ? 1f : 0f);    // grounded (1)

        // Goal info (7)
        Vector3 toEnd = end.localPosition - transform.localPosition;
        sensor.AddObservation(toEnd.normalized);                              // direction to goal (3)
        sensor.AddObservation(toEnd.magnitude);                               // distance to goal (1)
        sensor.AddObservation(next.localPosition - transform.localPosition);  // next platform rel pos (3)

        // Total manual observations: 14
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        Debug.Log("OnActionReceived called");

        float moveX = actions.ContinuousActions[0];
        float moveZ = actions.ContinuousActions[1];
        float jump  = actions.ContinuousActions[2];

        if (isGrounded)
        {
            rb.AddForce(new Vector3(moveX, 0, moveZ) * moveSpeed, ForceMode.VelocityChange);

            // Clamp horizontal speed
            Vector3 horizontalVel = new Vector3(rb.velocity.x, 0, rb.velocity.z);
            if (horizontalVel.magnitude > moveSpeed)
            {
                horizontalVel = horizontalVel.normalized * moveSpeed;
                rb.velocity = new Vector3(horizontalVel.x, rb.velocity.y, horizontalVel.z);
            }
        }

        if (jump > 0.5f && isGrounded && !hasJumped)
        {
            rb.AddForce(Vector3.up * jumpForce, ForceMode.Impulse);
            hasJumped = true;
        }

        // Progress shaping: reward for closing distance to goal each step
        float currDist = Vector3.Distance(transform.localPosition, area.endPlatform.localPosition);
        AddReward((prevDistToGoal - currDist) * 0.5f);
        prevDistToGoal = currDist;

        // Tiny survival bonus
        AddReward(0.001f);
    }

    public void TouchedLava()
    {
        AddReward(-1f);
        EndEpisode();
    }

    public void ReachedGoal()
    {
        AddReward(5f);
        EndEpisode();
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        Debug.Log("Heuristic called");
        var actions = actionsOut.ContinuousActions;
        actions[0] = Input.GetAxis("Horizontal");
        actions[1] = Input.GetAxis("Vertical");
        actions[2] = Input.GetKey(KeyCode.Space) ? 1f : 0f;
    }

    private void FixedUpdate()
    {
        isGrounded = Physics.Raycast(transform.position, Vector3.down, 1.1f, area.groundLayer);
        if (isGrounded) hasJumped = false;

        if (transform.localPosition.y < -5f)
        {
            AddReward(-1f);
            EndEpisode();
        }
    }

    private Transform GetNextPlatform()
    {
        Transform start  = area.startPlatform;
        Transform end    = area.endPlatform;
        Vector3   dir    = (end.localPosition - start.localPosition).normalized;
        float agentProg  = Vector3.Dot(transform.localPosition - start.localPosition, dir);

        Transform best    = end;
        float     bestDist = float.MaxValue;

        foreach (var p in area.middlePlatforms)
        {
            float pProg = Vector3.Dot(p.localPosition - start.localPosition, dir);
            if (pProg > agentProg)
            {
                float dist = Vector3.Distance(transform.localPosition, p.position);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    best     = p;
                }
            }
        }

        return best;
    }
}
