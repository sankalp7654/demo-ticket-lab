---
id: T04
title: Error codes and what they mean
area: technical
platforms: all
plans: all
updated: 2026-11-18
---

# Error codes and what they mean

Every Snapnest error has a code that starts with SN. Codes in the 1000s are about backup, 2000s about payments and 3000s about signing in.

## Backup errors

SN-1101: no internet connection. SN-1102: waiting for Wi-Fi. SN-1203: file type not supported on your plan. SN-1301: your storage is full.

## Payment errors

SN-2210: the UPI Autopay payment failed. SN-2211: your bank declined the card. SN-2305: the coupon code has expired.

## Sign-in errors

SN-3001: the code you typed has expired, so ask for a new one. SN-3002: too many wrong attempts, so wait 30 minutes.

## SN-1203 in detail

The app skipped a file because your plan doesn't include that type. This is most often a RAW photo from a camera, such as CR3 or NEF. The rest of your backup carries on as normal.
