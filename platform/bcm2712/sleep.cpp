#include "sleep.hpp"

#include "power_plane.hpp"
#include "service_class.hpp"
#include "uart_log.hpp"
#include "vc_mailbox.hpp"
#include "wifi_cyw43455.hpp"

namespace pectin::sleep {
namespace {

inline constexpr uint32_t kInstanceBytes = 0x180;
ServiceClass<kInstanceBytes> service{};

bool define() noexcept {
    void *module = kpi_OSMetaClass_preModLoad("com.apple.driver.FairPlayIOKit");
    if (!module) return false;
    const bool named = service.type.init("PectinSleep", &kpi_gMetaClass_IOService, kInstanceBytes,
                                         [](const OSMetaClass *) -> OSObject * { return nullptr; });
    if (kpi_OSMetaClass_postModLoad(module) != 0 || !named) return false;
    return service.prepare(kpi_vtable_IOService, kpi::kVtableSlotsIOService, [](uint64_t *methods) {
        const auto keep = +[](void *) noexcept {};
        set_vslot(methods, kpi::kSlotDtorD1, keep);
        set_vslot(methods, kpi::kSlotDtorD0, keep);
        set_vslot(methods, kpi::kSlotGetMetaClass,
                  +[](const void *) noexcept -> const OSMetaClass * { return service.type.as_meta(); });
        // Unlike the messages for sleep and wake, this also reports a wake with the screen off.
        set_vslot(methods, kpi::kSlotSetPowerState, +[](void *, uint64_t state, IOService *) noexcept -> IOReturn {
            const bool asleep = state == 0;
            if (asleep) wifi::set_asleep(true);
            mbox::set_asleep(asleep);   // last, because the work before it is faster at full speed
            if (!asleep) wifi::set_asleep(false);
            return kIOReturnSuccess;   // kIOPMAckImplied
        });
    });
}

bool publish() noexcept {
    auto *resources = kpi_IOService_getResourceService();
    if (!resources || !define()) return false;
    auto *node = service.create(kpi_IOService_ctor);
    if (!node || !kpi_IOService_init(node, nullptr)) return false;
    kpi_IORegistryEntry_setName(node, "PectinSleep", nullptr);
    return kpi_IOService_attach(node, resources) && kpi_IOService_start(node, resources) && power::join(node);
}

} // namespace

void start() noexcept {
    if (!publish()) klog("[pectin:sleep] not in the power plane: sleep saves less power\n");
}

} // namespace pectin::sleep
