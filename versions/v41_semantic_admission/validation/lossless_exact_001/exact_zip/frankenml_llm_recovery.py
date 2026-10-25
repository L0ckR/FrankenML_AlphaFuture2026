"""Deadline-bound recovery without sleeping the sequential model-search owner.

The narrow retry-after parser and exponential jitter calculation below are
adapted from OpenAI Python SDK v1.68.2, BaseClient._parse_retry_after_header and
BaseClient._calculate_retry_timeout, under Apache-2.0. Original source:
https://github.com/openai/openai-python/blob/v1.68.2/src/openai/_base_client.py
Changes: dependency-free header access, injectable clocks/randomness, finite
number validation, and preserving long Retry-After values instead of retrying
early. Scheduling is original code: it returns monotonic admission times and
never performs network I/O or sleeps. Full upstream license is embedded below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import email.utils
import math
import random
import time


def retry_after_seconds(headers, *, wall_time=None):
    """Adapted SDK parser. A valid server delay is a minimum, including >60s."""
    if not headers:
        return None
    for name, divisor in (("retry-after-ms", 1000.), ("retry-after", 1.)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) / divisor
        except (TypeError, ValueError, OverflowError):
            if name != "retry-after":
                continue
            try:
                parsed = email.utils.parsedate_to_datetime(str(value))
                seconds = parsed.timestamp() - (time.time() if wall_time is None else wall_time)
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def exponential_delay(failures, *, initial=.5, maximum=60., jitter=None):
    """SDK exponential backoff/jitter, bounded before exponentiation."""
    nb_retries = min(max(0, failures - 1), 16)
    sleep_seconds = min(initial * pow(2., nb_retries), maximum)
    jitter = random.random() if jitter is None else min(1., max(0., jitter))
    return max(0., sleep_seconds * (1 - .25 * jitter))


@dataclass(frozen=True)
class Failure:
    kind: str
    category: str
    reason: str
    retry_after: float | None = None


def classify_failure(exc, *, response_received=False):
    status = getattr(exc, "status_code", None)
    kind = getattr(exc, "transport_exception_type", type(exc).__name__)
    code = str(getattr(exc, "code", "") or "").lower()
    detail = str(exc).lower()
    if "modeldeprecated" in (kind + detail).lower():
        return Failure("permanent", "api_http", "model_deprecated")
    if code in {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}:
        return Failure("permanent", "api_http", "provider_quota_requires_action")
    if status in {301, 302, 303, 307, 308, 401, 403, 404, 410}:
        return Failure("permanent", "api_http", "provider_http_410_gone" if status == 410 else "provider_configuration_rejected")
    # A rejected request can be specific to this role/context. It must not
    # disable an independent review or poison the configured provider forever.
    if status is not None and status not in {408, 409, 429} and not 500 <= status < 600:
        return Failure("request", "api_http", "request_rejected")
    if status is not None or not response_received:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        delay = getattr(exc, "retry_after_seconds", None)
        if delay is None:
            delay = retry_after_seconds(headers)
        if getattr(exc, "should_retry", None) is False or (headers and headers.get("x-should-retry") == "false"):
            return Failure("request", "api_http", "provider_declined_retry")
        category = "api_http" if status is not None else "api_timeout" if "timeout" in kind.lower() else "api_transport"
        return Failure("transient", category, "provider_cooldown", delay)
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return Failure("schema", "api_response_schema", "response_schema_invalid")
    return Failure("internal", "client_processing", "response_processing_failed")


@dataclass
class RecoveryState:
    provider_failures: int = 0
    provider_ready_at: float = 0.
    role_failures: dict = field(default_factory=dict)
    role_ready_at: dict = field(default_factory=dict)

    def remaining(self, purpose, now):
        return max(0., self.provider_ready_at - now,
                   self.role_ready_at.get(purpose, 0.) - now)

    def block_reason(self, purpose, now):
        if now < self.provider_ready_at:
            return "provider_cooldown"
        if now < self.role_ready_at.get(purpose, 0.):
            return "role_cooldown"
        return None

    def received_response(self):
        # Malformed model JSON still proves that the transport is available.
        self.provider_failures = 0
        self.provider_ready_at = 0.

    def succeeded(self, purpose):
        self.received_response()
        self.role_failures.pop(purpose, None)
        self.role_ready_at.pop(purpose, None)

    def failed(self, purpose, failure, now, *, defer_schema=False):
        if failure.kind == "transient":
            self.provider_failures += 1
            delay = exponential_delay(self.provider_failures, initial=5.)
            # Never shorten Retry-After to the client's retry cap. The caller's
            # absolute deadline still governs whether another request can run.
            if failure.retry_after is not None:
                delay = max(delay, failure.retry_after)
            self.provider_ready_at = max(self.provider_ready_at, now + delay)
        elif failure.kind in {"schema", "request", "internal"}:
            count = self.role_failures.get(purpose, 0) + 1
            self.role_failures[purpose] = count
            if failure.kind in {"request", "internal"} or defer_schema:
                self.role_ready_at[purpose] = now + exponential_delay(count, initial=2., maximum=30.)
        return self.remaining(purpose, now)

    def summary(self, purpose, now):
        return {"next_retry_seconds": round(self.remaining(purpose, now), 3),
                "provider_failures": self.provider_failures,
                "role_failures": dict(self.role_failures),
                "block_reason": self.block_reason(purpose, now),
                "scope": "Transient cooldowns expire automatically; schema failures are role-local."}


# Upstream OpenAI Python SDK v1.68.2 license retained for redistributed helpers.
OPENAI_PYTHON_LICENSE = """
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2025 OpenAI

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

"""
